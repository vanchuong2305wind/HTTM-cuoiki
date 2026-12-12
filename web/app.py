"""Minimalist local Flask web workbench for Reflexion experiments and trace inspection."""

import hashlib
import json
import os
import secrets
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml
from flask import Flask, Response, abort, jsonify, redirect, render_template, request, send_from_directory, url_for

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.llm.client import LLMRateLimitError, OpenAICompatClient
from src.programming.agent import ProgrammingExperimentRunner
from src.reasoning.agent import ReasoningExperimentRunner
from web.context_samples import CONTEXT_SAMPLES, build_context_sample_mock
from web.groq_keys import GROQ_KEYS_PATH, add_groq_key, read_groq_keys, remove_groq_key
from web.offline_mock import build_offline_programming_mock, build_offline_reasoning_mock


DATASET_FILES = {
    "humaneval": ROOT_DIR / "data" / "processed" / "humaneval.jsonl",
    "mbpp": ROOT_DIR / "data" / "processed" / "mbpp_test.jsonl",
    "hotpotqa": ROOT_DIR / "data" / "processed" / "hotpotqa_100.jsonl",
}

PAIRED_HUMANEVAL_RUN = "groq_gpt_oss20b_low_humaneval164_20261211_122345"

PAPER_REFERENCE = {
    "programming_table1_table2": [
        {"benchmark": "HumanEval (Python)", "base": 80.1, "reflexion": 91.0, "tp": 0.99, "fn": 0.40, "fp": 0.01, "tn": 0.60},
        {"benchmark": "MBPP (Python)", "base": 80.1, "reflexion": 77.1, "tp": 0.84, "fn": 0.59, "fp": 0.16, "tn": 0.41},
        {"benchmark": "HumanEval (Rust - 50 hardest)", "base": 60.0, "reflexion": 68.0, "tp": 0.87, "fn": 0.37, "fp": 0.13, "tn": 0.63},
        {"benchmark": "MBPP (Rust)", "base": 70.9, "reflexion": 75.4, "tp": 0.84, "fn": 0.51, "fp": 0.16, "tn": 0.49},
        {"benchmark": "Leetcode Hard (Python)", "base": 7.5, "reflexion": 15.0, "tp": None, "fn": None, "fp": None, "tn": None},
    ],
    "programming_ablation_table3": [
        {"approach": "Base model", "test_gen": False, "self_reflection": False, "pass_at_1": 60.0},
        {"approach": "Test generation omission", "test_gen": False, "self_reflection": True, "pass_at_1": 52.0},
        {"approach": "Self-reflection omission", "test_gen": True, "self_reflection": False, "pass_at_1": 60.0},
        {"approach": "Reflexion", "test_gen": True, "self_reflection": True, "pass_at_1": 68.0},
    ],
    "reasoning_table5": [
        {"setup": "CoT (GT) + text-davinci-003", "baseline": 60.0, "reflexion": 77.0, "delta": "+17.0%"},
        {"setup": "CoT (GT) + gpt-3.5-turbo", "baseline": 57.0, "reflexion": 71.0, "delta": "+14.0%"},
        {"setup": "CoT (GT) + gpt-4", "baseline": 68.0, "reflexion": 80.0, "delta": "+12.0%"},
        {"setup": "ReAct + text-davinci-003", "baseline": 30.0, "reflexion": 55.0, "delta": "+25.0%"},
        {"setup": "ReAct + gpt-3.5-turbo", "baseline": 26.0, "reflexion": 38.0, "delta": "+12.0%"},
        {"setup": "ReAct + gpt-4", "baseline": 39.0, "reflexion": 51.0, "delta": "+12.0%"},
    ],
}

PROG_MODE_FLAGS = {
    "base": {"max_trials": 1, "use_test_generation": False, "use_self_reflection": False},
    "no_test": {"max_trials": 3, "use_test_generation": False, "use_self_reflection": True},
    "no_reflection": {"max_trials": 3, "use_test_generation": True, "use_self_reflection": False},
    "reflexion": {"max_trials": 3, "use_test_generation": True, "use_self_reflection": True},
}

PROGRAMMING_DEMO_TASKS = {
    "HumanEval/77": ("Số lập phương", "Kiểm tra số nguyên có phải lập phương. Ví dụ −8 và 27 đạt, còn −2 và 180 trượt."),
    "HumanEval/64": ("Đếm nguyên âm", "Đếm a, e, i, o, u trong một từ, không phân biệt hoa thường. Chỉ tính y khi đứng cuối."),
    "HumanEval/123": ("Số lẻ trong dãy Collatz", "Lấy các số lẻ trong dãy Collatz từ n đến 1 và trả về theo thứ tự tăng dần."),
}
PROGRAMMING_DEMO_MEMORY = {"fifo": "FIFO", "smart": "Smart Memory", "evidence": "Smart Memory có bằng chứng"}


def _load_jsonl_cached() -> Dict[str, List[Dict[str, Any]]]:
    loaded: Dict[str, List[Dict[str, Any]]] = {}
    for name, path in DATASET_FILES.items():
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                loaded[name] = [json.loads(line) for line in f if line.strip()]
        else:
            loaded[name] = []
    return loaded


def _load_model_profiles() -> Dict[str, Dict[str, Any]]:
    cfg_path = ROOT_DIR / "configs" / "models.yaml"
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("profiles", {})


def _load_paired_humaneval(runs_root: Path):
    run = runs_root / PAIRED_HUMANEVAL_RUN
    try:
        report_bytes = (run / "comparison_partial.json").read_bytes()
        report = json.loads(report_bytes)
        settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
        model = settings["model"]
        pairs = report["paired_records"]
        ids = {pair["task_id"] for pair in pairs}
        n = len(pairs)
        total = report["total_available"]
        if not n or n != report["n"] or len(ids) != n or settings["n"] != total or n > total:
            return None

        rows = []
        for arm, label, token_field in (
            ("base", "Base, nộp mã đầu tiên", "base_tokens"),
            ("reflexion_last", "Reflexion FIFO, nộp bản cuối", "reflexion_tokens"),
            ("reflexion_selected", "Reflexion FIFO, chọn theo điểm test nội bộ", "reflexion_tokens"),
        ):
            outcomes = [pair[arm] for pair in pairs]
            if any(len(outcome) != 2 or not all(isinstance(x, bool) for x in outcome) for outcome in outcomes):
                return None
            humaneval, plus = (sum(outcome[index] for outcome in outcomes) for index in (0, 1))
            rows.append({
                "label": label,
                "humaneval_correct": humaneval,
                "humanevalplus_correct": plus,
                "avg_tokens": sum(pair[token_field] for pair in pairs) / n,
            })
    except (OSError, ValueError, KeyError, TypeError):
        return None

    audit = None
    try:
        saved_audit = json.loads((run / "comparison_audit.json").read_text(encoding="utf-8"))
        if saved_audit.get("n") == n and saved_audit.get("source_sha256") == hashlib.sha256(report_bytes).hexdigest():
            audit = saved_audit
    except (OSError, ValueError, AttributeError):
        pass
    changes = {}
    for index, benchmark in enumerate(("HumanEval", "HumanEval+")):
        changes[benchmark] = {
            "gains": [p["task_id"] for p in pairs if not p["base"][index] and p["reflexion_selected"][index]],
            "losses": [p["task_id"] for p in pairs if p["base"][index] and not p["reflexion_selected"][index]],
        }
    return {"n": n, "total": total, "model": model, "rows": rows, "audit": audit, "changes": changes}


def _load_collatz_case(runs_root: Path):
    """Compare the recorded submissions only when they use identical candidates."""
    runs = ("groq_gpt_oss20b_low_humaneval123_153965fc", "groq_gpt_oss20b_low_humaneval123_selection_941a427b")
    try:
        last, selected = (json.loads((runs_root / run / "records.jsonl").read_text(encoding="utf-8")) for run in runs)
        trials = selected["trials"]
        if (last["task_id"] != "HumanEval/123" or selected["task_id"] != last["task_id"]
                or last["generated_tests"] != selected["generated_tests"]
                or [t["output"] for t in last["trials"]] != [t["output"] for t in trials]):
            return None
        submissions = []
        for record, index, label, run in (
            (last, len(trials) - 1, "Nộp lượt cuối", runs[0]),
            (selected, selected["selected_trial"], "Chọn theo điểm nội bộ", runs[1]),
        ):
            if record["final_code"] != trials[index]["output"]:
                return None
            submissions.append(dict(label=label, trial=index + 1, original=record["gt_passed"],
                                    plus=record["plus_passed"], run=run))
        return {"scores": [t["eval_result"]["details"] for t in trials], "submissions": submissions}
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def _search_context(llm, question):
    search = llm.search_web(question)
    context = "\n\n".join(f"{source['title']}\n{source['text']}" for source in search.sources)
    return search, context


def _qa_step_response(task, question, llm, offline, runner, evidence="", search_web=False):
    def events():
        strategy = runner.strategy
        yield {"kind": "input", "question": question, "model": llm.model, "offline": offline,
               "strategy": strategy, "context": "" if strategy.startswith("react") else task.get("gt_context", ""),
               "pages": len(task.get("paragraphs", [])), "search_web": search_web}
        search_tokens = 0
        run_task = task
        if search_web:
            try:
                search, context = _search_context(llm, question)
            except RuntimeError:
                yield {"kind": "error", "message": "Groq chưa hoàn tất bước tra web. Bạn có thể thử gửi lại hoặc dán nguồn vào Ngữ cảnh."}
                return
            search_tokens = search.prompt_tokens + search.completion_tokens
            yield {"kind": "sources", "sources": search.sources}
            if not context:
                yield {"kind": "done", "answer": "Chưa tìm được nguồn để trả lời.", "reason": "no_sources",
                       "count": 0, "tokens": search_tokens}
                return
            run_task = {**task, "gt_context": context}
        result = yield from runner.solve_steps(run_task)
        tokens = result["total_prompt_tokens"] + result["total_completion_tokens"] + search_tokens
        review = result["trials"][-1]["eval_result"]["details"].get("review")
        final_answer = result["final_answer"]
        if runner.self_review and review not in ("accept", "insufficient"):
            final_answer = "Chưa có câu trả lời đủ căn cứ."
        yield {"kind": "done", "answer": final_answer, "reason": result["stop_reason"],
               "count": result["num_trials"], "self_review": runner.self_review,
               "review": review,
               "evidence": evidence, "tokens": None if offline else tokens}

    def lines():
        try:
            for event in events():
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception:
            yield json.dumps({"kind": "error", "message": "Lượt chạy bị gián đoạn. Hãy kiểm tra kết nối hoặc cấu hình mô hình rồi thử lại."}) + "\n"

    return Response(lines(), mimetype="application/x-ndjson", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


def _programming_demo_steps(problem, runner):
    yield {"kind": "input", "model": runner.llm.model, "strategy": "programming",
           "question": PROGRAMMING_DEMO_TASKS[problem["task_id"]][1], "context": problem["prompt"],
           "task_id": problem["task_id"], "memory_label": PROGRAMMING_DEMO_MEMORY[runner.memory_type]}
    run = runner.solve_steps(problem, report_progress=True)
    while True:
        try:
            event = next(run)
        except StopIteration as end:
            result = end.value
            break
        if event["kind"] == "answer":
            yield {"kind": "solution", "trial": event["trial"], "code": event["answer"]}
        elif event["kind"] == "grade":
            details = event["details"]
            failures = [{"test": test["test"], "error": test["error"].splitlines()[-1] if test["error"] else ""}
                        for test in details["per_test"] if not test["passed"]]
            yield {"kind": "test_grade", "trial": event["trial"], "passed": details["tests_passed"],
                   "total": len(details["per_test"]), "failures": failures, "feedback": event["feedback"],
                   "evidence": details.get("memory_evidence", [])}
        else:
            yield event
    yield {"kind": "done", "count": result["num_trials"], "standard_passed": result["gt_passed"],
           "plus_passed": result.get("plus_passed"), "reason": result["stop_reason"],
           "tokens": result["total_prompt_tokens"] + result["total_completion_tokens"]}


def create_app(
    runs_dir: Path = None,
    figures_dir: Path = None,
    memory_report_path: Path = None,
    groq_keys_path: Path = GROQ_KEYS_PATH,
) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(ROOT_DIR / "web" / "templates"),
        static_folder=str(ROOT_DIR / "web" / "static"),
    )

    datasets = _load_jsonl_cached()
    runs_root = runs_dir or (ROOT_DIR / "results" / "runs")
    figs_root = figures_dir or (ROOT_DIR / "results" / "figures")
    mem_report_file = memory_report_path or (ROOT_DIR / "results" / "memory_experiment" / "memory_report.json")
    key_form_token = secrets.token_urlsafe(32)

    @app.route("/keys", methods=["GET", "POST"])
    def manage_keys():
        if request.host.split(":", 1)[0] not in ("127.0.0.1", "localhost"):
            abort(403)
        error = ""
        status = 200
        try:
            if request.method == "POST":
                if request.form.get("token") != key_form_token:
                    abort(403)
                action = request.form.get("action")
                if action == "add":
                    added = add_groq_key(groq_keys_path, request.form.get("api_key", "").strip())
                    return redirect(url_for("manage_keys", status="added" if added else "duplicate"), code=303)
                if action == "remove":
                    remove_groq_key(groq_keys_path, int(request.form["key_id"]))
                    return redirect(url_for("manage_keys", status="removed"), code=303)
                abort(400)
        except ValueError as exc:
            error, status = str(exc), 400
        except (OSError, sqlite3.Error):
            error, status = "Không lưu được thay đổi. Hãy kiểm tra quyền ghi của máy chủ.", 500
        try:
            keys = [(key_id, key[-4:]) for key_id, key in read_groq_keys(groq_keys_path)]
        except (OSError, sqlite3.Error):
            keys = []
            error, status = "Không đọc được danh sách khóa đã lưu.", 500
        page = render_template("keys.html", keys=keys, token=key_form_token, error=error,
                               env_configured=bool(os.getenv("GROQ_API_KEY")))
        return page, status, {"Cache-Control": "no-store"}

    @app.route("/")
    def index():
        preview_fields = ("title", "question", "context", "source", "source_url")
        samples = {name: {key: sample.get(key) for key in preview_fields}
                   for name, sample in CONTEXT_SAMPLES.items()}
        return render_template("context.html", samples=samples)

    @app.get("/demo/ba-luot")
    def repair_demo():
        run_path = runs_root / "groq_humaneval30_seed42_8ef22b74_retry" / "reflexion"
        try:
            with (run_path / "records.jsonl").open(encoding="utf-8") as log:
                record = next(row for row in map(json.loads, log) if row["task_id"] == "HumanEval/77")
            model = json.loads((run_path / "summary.json").read_text(encoding="utf-8"))["model"]
        except (OSError, ValueError, KeyError, StopIteration):
            return "Chưa có nhật ký cho ca demo ba lượt.", 404

        question = "Làm sao kiểm tra một số nguyên có phải là lập phương của một số nguyên không?"
        answers = (
            "Lời giải lấy căn bậc ba trực tiếp. Hai phép thử với số âm gặp lỗi.",
            "Lượt sửa chỉ tạo phần khai báo và chưa thực hiện phép kiểm tra.",
            "Lời giải lấy căn bậc ba của trị tuyệt đối, rồi kiểm tra bằng cách lập phương lại.",
        )
        notes = (
            "Số âm làm phép tính sinh số phức. Hãy tính trên trị tuyệt đối rồi xử lý dấu khi kiểm tra.",
            "Lời giải đang trống. Hãy viết đầy đủ các bước tính căn, làm tròn và kiểm tra lại.",
        )
        steps = [{
            "kind": "input", "model": model, "recorded": True, "strategy": "programming",
            "question": question, "context": "Ví dụ −8 = (−2)³ nên đạt. 27 và 0 cũng đạt. 180 và −2 không đạt.",
        }, {"kind": "test_pack", "tests": record["generated_tests"]}]
        for index, trial in enumerate(record["trials"], start=1):
            if index > 1:
                steps.append({"kind": "memory", "trial": index, "notes": trial["memory_used"], "memory_type": "fifo",
                              "summary": notes[index - 2]})
            steps.append({"kind": "solution", "trial": index, "code": trial["output"], "summary": answers[index - 1]})
            evaluation = trial["eval_result"]
            details = evaluation["details"]
            failures = [{"test": test["test"], "error": test["error"].splitlines()[-1] if test["error"] else ""}
                        for test in details["per_test"] if not test["passed"]]
            steps.append({"kind": "test_grade", "trial": index, "passed": details["tests_passed"],
                          "total": details["tests_used"], "failures": failures})
            if trial["reflection"]:
                steps.append({"kind": "reflection", "trial": index, "text": trial["reflection"], "summary": notes[index - 1]})
        steps.append({"kind": "done", "count": record["num_trials"], "standard_passed": record["gt_passed"],
                      "plus_passed": record["plus_passed"]})
        return render_template("repair_demo.html", question=question, steps=steps)

    @app.get("/demo/humaneval")
    def programming_demo():
        problems = {
            problem["task_id"]: {"title": PROGRAMMING_DEMO_TASKS[problem["task_id"]][0],
                                 "description": PROGRAMMING_DEMO_TASKS[problem["task_id"]][1],
                                 "prompt": problem["prompt"].strip()}
            for problem in datasets["humaneval"] if problem["task_id"] in PROGRAMMING_DEMO_TASKS
        }
        return render_template("programming_demo.html", problems=problems, memories=PROGRAMMING_DEMO_MEMORY)

    @app.post("/api/demo/humaneval")
    def run_programming_demo():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            abort(400)
        task_id = payload.get("task_id")
        memory = payload.get("memory_type", "fifo")
        if not isinstance(task_id, str) or task_id not in PROGRAMMING_DEMO_TASKS:
            return jsonify({"error": "Hãy chọn một đề HumanEval trong danh sách demo."}), 400
        if not isinstance(memory, str) or memory not in PROGRAMMING_DEMO_MEMORY:
            return jsonify({"error": "Hãy chọn cấu hình bộ nhớ trong danh sách."}), 400
        problem = next((item for item in datasets["humaneval"] if item["task_id"] == task_id), None)
        if problem is None:
            return jsonify({"error": "Chưa tải được đề HumanEval này."}), 404
        try:
            llm = _build_client({"profile": "groq_gpt_oss20b"}, use_cache=False, interactive=True)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        runner = ProgrammingExperimentRunner(llm, max_trials=4, memory_capacity=3,
                                             memory_type=memory, memory_token_budget=128)

        def lines():
            try:
                for event in _programming_demo_steps(problem, runner):
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            except LLMRateLimitError as exc:
                message = "Groq đang giới hạn lượt gọi hoặc lượng token (HTTP 429)."
                if exc.retry_after:
                    message += f" Thử chạy lại sau khoảng {exc.retry_after} giây."
                yield json.dumps({"kind": "error", "message": message}, ensure_ascii=False) + "\n"
            except Exception:
                app.logger.warning("HumanEval demo interrupted for %s", task_id)
                yield json.dumps({"kind": "error", "message": "Lượt chạy bị gián đoạn. Hãy kiểm tra Groq rồi thử lại."}) + "\n"

        return Response(lines(), mimetype="application/x-ndjson",
                        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.get("/hotpotqa")
    def hotpot_demo():
        questions = datasets["hotpotqa"]
        task_id = request.args.get("task")
        item = next((q for q in questions if q["task_id"] == task_id), None)
        if task_id and item is None:
            return "Không tìm thấy câu hỏi HotPotQA.", 404
        return render_template("hotpotqa.html", questions=questions,
                               item=item or (questions[0] if questions else None))

    def saved_runs():
        for path in sorted(runs_root.rglob("summary.json")):
            try:
                summary = json.loads(path.read_text(encoding="utf-8"))
                yield {**summary, "run_path": path.parent.relative_to(runs_root).as_posix()}
            except (OSError, ValueError, TypeError):
                continue

    @app.route("/results")
    def results_page():
        qa_runs = [run for run in saved_runs() if run.get("benchmark") == "hotpotqa"
                   and run.get("task_type") == "reasoning" and run.get("n")
                   and isinstance(run.get("exact_match"), (int, float))]
        return render_template("results.html", paired_humaneval=_load_paired_humaneval(runs_root),
                               paper=PAPER_REFERENCE, qa_runs=qa_runs, qa_count=len(datasets["hotpotqa"]),
                               collatz=_load_collatz_case(runs_root))

    @app.route("/workbench")
    def workbench():
        return render_template("index.html", paired_humaneval=_load_paired_humaneval(runs_root))

    @app.route("/api/paired-humaneval")
    def api_paired_humaneval():
        return send_from_directory(runs_root / PAIRED_HUMANEVAL_RUN, "comparison_partial.json")

    @app.route("/api/paired-humaneval/audit")
    def api_paired_humaneval_audit():
        return send_from_directory(runs_root / PAIRED_HUMANEVAL_RUN, "comparison_audit.json")

    @app.route("/api/config")
    def api_config():
        profiles = _load_model_profiles()
        saved_groq = bool(read_groq_keys(groq_keys_path))
        safe_profiles = []
        for name, spec in profiles.items():
            env_name = spec.get("api_key_env", "OPENAI_API_KEY")
            base_url = spec.get("base_url", "")
            is_local = "localhost" in base_url or "127.0.0.1" in base_url
            safe_profiles.append(
                {
                    "name": name,
                    "model": spec.get("model", ""),
                    "base_url": base_url,
                    "api_key_env": env_name,
                    "key_configured": bool(os.getenv(env_name)) or is_local or (
                        env_name == "GROQ_API_KEY" and base_url.rstrip("/") == "https://api.groq.com/openai/v1" and saved_groq
                    ),
                    "is_local": is_local,
                }
            )
        return jsonify(
            {
                "profiles": safe_profiles,
                "datasets": {k: len(v) for k, v in datasets.items()},
                "paper_reference": PAPER_REFERENCE,
            }
        )

    @app.route("/api/datasets/<name>")
    def api_dataset_list(name: str):
        if name not in datasets:
            return jsonify({"error": f"Unknown dataset: {name}"}), 404
        items = datasets[name]
        q = request.args.get("q", "").strip().lower()
        offset = max(0, int(request.args.get("offset", 0)))
        limit = min(100, max(1, int(request.args.get("limit", 25))))

        if q:
            filtered = []
            for item in items:
                haystack = " ".join(
                    str(item.get(k, ""))
                    for k in ("task_id", "entry_point", "question", "description", "prompt")
                ).lower()
                if q in haystack:
                    filtered.append(item)
        else:
            filtered = items

        page = filtered[offset : offset + limit]
        compact = []
        for item in page:
            if name in ("humaneval", "mbpp"):
                compact.append(
                    {
                        "task_id": item["task_id"],
                        "entry_point": item["entry_point"],
                        "preview": (item.get("description") or item["prompt"]).strip().splitlines()[0][:120],
                    }
                )
            else:
                compact.append(
                    {
                        "task_id": item["task_id"],
                        "question": item["question"],
                        "answer": item["answer"],
                        "type": item.get("type", ""),
                        "level": item.get("level", ""),
                    }
                )
        return jsonify({"dataset": name, "total": len(filtered), "offset": offset, "limit": limit, "items": compact})

    @app.route("/api/datasets/<name>/<path:task_id>")
    def api_dataset_item(name: str, task_id: str):
        if name not in datasets:
            return jsonify({"error": f"Unknown dataset: {name}"}), 404
        for item in datasets[name]:
            if item["task_id"] == task_id:
                return jsonify(item)
        return jsonify({"error": f"Task not found: {task_id}"}), 404

    def _build_client(payload: Dict[str, Any], *, use_cache=True, interactive=False):
        profiles = _load_model_profiles()
        profile_name = payload.get("profile", "groq_llama8b")
        if profile_name not in profiles:
            raise ValueError(f"Unknown model profile: {profile_name}")
        spec = profiles[profile_name]
        base_url = spec["base_url"]
        env_name = spec.get("api_key_env", "OPENAI_API_KEY")
        is_local = "localhost" in base_url or "127.0.0.1" in base_url
        # Request-scoped API keys stay scoped to this call.
        requested_key = (payload.get("api_key") or "").strip()
        keys = [requested_key] if requested_key else [os.getenv(env_name, "").strip()]
        if not requested_key and env_name == "GROQ_API_KEY" and base_url.rstrip("/") == "https://api.groq.com/openai/v1":
            keys.extend(key for _, key in read_groq_keys(groq_keys_path))
        keys = list(dict.fromkeys(key for key in keys if key))
        api_key = keys[0] if keys else ""
        if not api_key and not is_local:
            if env_name == "GROQ_API_KEY":
                raise ValueError("Chưa có khóa Groq. Mở mục Khóa API để lưu khóa rồi chạy lại.")
            raise ValueError(
                f"Chưa có API key cho profile '{profile_name}'. Nhập API key vào ô cấu hình hoặc đặt biến môi trường {env_name}."
            )
        model_name = (payload.get("model_override") or "").strip() or spec["model"]
        return OpenAICompatClient(
            model=model_name,
            base_url=base_url,
            api_key=api_key or "ollama",
            api_key_env=env_name,
            cache_path=str(ROOT_DIR / "results" / "cache" / "llm_cache.sqlite") if use_cache else None,
            fallback_api_keys=keys[1:],
            **({"timeout": 20.0, "max_retries": 2, "max_retry_wait": 5.0} if interactive else {}),
            reasoning_effort=spec.get("reasoning_effort") if model_name == spec["model"] else None,
        )

    @app.route("/api/context-demo", methods=["POST"])
    def api_context_demo():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Yêu cầu phải là một đối tượng JSON."}), 400
        sample_id = payload.get("sample_id")
        sample = CONTEXT_SAMPLES.get(sample_id) if isinstance(sample_id, str) else None
        if sample_id is not None and sample is None:
            return jsonify({"error": "Không tìm thấy ví dụ đã chọn."}), 400
        offline = sample is not None and payload.get("live") is not True

        fields = sample if sample is not None else payload
        question, context = (fields.get(key, "") for key in ("question", "context"))
        answer = sample["answer"] if offline else payload.get("answer", "")
        evidence = sample["evidence"] if offline else ""
        if not all(isinstance(value, str) for value in (question, context, answer)):
            return jsonify({"error": "Câu hỏi, tài liệu và đáp án cần ở dạng văn bản."}), 400
        question, context, answer = question.strip(), context.strip(), answer.strip()
        if not question:
            return jsonify({"error": "Nhập câu hỏi trước khi gửi."}), 400
        search_web = sample is None and not context
        if answer and (context or search_web):
            question += ("\nChỉ dùng thông tin trong tài liệu đã cho. "
                         "Nếu tài liệu thiếu căn cứ, trả lời Chưa đủ thông tin.")

        task = {
            "task_id": "ContextDemo",
            "question": question,
            "gt_context": context,
            "answer": answer,
        }
        try:
            if not offline:
                profile = payload.get("profile", "groq_gpt_oss20b")
                api_key = payload.get("api_key", "")
                if not isinstance(profile, str) or not isinstance(api_key, str):
                    return jsonify({"error": "Cấu hình mô hình không hợp lệ."}), 400
                if search_web and profile != "groq_gpt_oss20b":
                    return jsonify({"error": "Tra web trong demo dùng cấu hình Groq GPT-OSS 20B."}), 400
                llm = _build_client({"profile": profile, "api_key": api_key}, use_cache=False)
            else:
                llm = build_context_sample_mock(sample)

            strategy = "cot_gt_reflexion" if context or search_web else "cot_reflexion"
            runner = ReasoningExperimentRunner(llm=llm, strategy=strategy, max_trials=3, self_review=not answer)
            if request.accept_mimetypes.best == "application/x-ndjson":
                return _qa_step_response(task, fields["question"].strip(), llm, offline, runner, evidence, search_web)
            sources = []
            if search_web:
                search, task["gt_context"] = _search_context(llm, fields["question"].strip())
                sources = search.sources
                if not sources:
                    return jsonify({"error": "Chưa tìm được nguồn để trả lời."}), 422
            result = runner.solve(task)
            trials = [
                {
                    "answer": trial["output"],
                    "passed": trial["eval_result"]["passed"] if answer else None,
                    "exact_match": trial["eval_result"]["details"].get("exact_match"),
                    "f1": trial["eval_result"]["details"].get("f1"),
                    "review": trial["eval_result"]["details"].get("review"),
                    "feedback": trial["eval_result"]["feedback"],
                    "reflection": trial["reflection"],
                    "memory_used": trial["memory_used"],
                }
                for trial in result["trials"]
            ]
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except RuntimeError:
            return jsonify({"error": "API mô hình không trả được kết quả. Hãy kiểm tra khóa hoặc thử lại."}), 502

        return jsonify({
            "model": llm.model,
            "offline_mock": offline,
            "reference": answer,
            "trials": trials,
            "evidence": evidence,
            "sources": sources,
        })

    @app.route("/api/run", methods=["POST"])
    def api_run():
        payload = request.get_json(silent=True) or {}
        domain = payload.get("domain", "programming")
        offline_mock = bool(payload.get("offline_mock", False))
        temperature = float(payload.get("temperature", 0.0))
        memory_type = payload.get("memory_type", "fifo")
        allowed_memory = ("fifo", "smart", "evidence") if domain == "programming" else ("fifo", "smart")
        if memory_type not in allowed_memory:
            return jsonify({"error": f"Invalid memory_type: {memory_type}"}), 400
        memory_budget = int(payload.get("memory_budget", 180))
        stop_on_stagnation = bool(payload.get("stop_on_stagnation", False))
        try:
            if domain == "programming":
                raw_thresh = payload.get("score_threshold")
                score_threshold = float(raw_thresh) if raw_thresh not in (None, "") else None
                mode = payload.get("mode", "reflexion")
                if mode not in PROG_MODE_FLAGS:
                    return jsonify({"error": f"Invalid mode: {mode}"}), 400
                flags = dict(PROG_MODE_FLAGS[mode])
                max_trials = int(payload.get("max_trials", flags["max_trials"]))
                if mode == "base":
                    max_trials = 1
                max_tests = int(payload.get("max_tests", 6))
                mem_cap = int(payload.get("memory_capacity", 1))

                if payload.get("use_custom"):
                    entry_point = (payload.get("custom_entry_point") or "solve").strip()
                    prompt_text = payload.get("custom_prompt", "").strip()
                    gt_test = payload.get("custom_test", "").strip()
                    if not prompt_text:
                        return jsonify({"error": "Vui lòng nhập đặc tả hàm Python."}), 400
                    problem = {
                        "task_id": "Custom/001",
                        "entry_point": entry_point,
                        "prompt": prompt_text + ("\n" if not prompt_text.endswith("\n") else ""),
                        "test": gt_test or f"assert callable({entry_point})",
                        "benchmark": "mbpp",
                    }
                else:
                    ds_name = payload.get("dataset", "humaneval")
                    task_id = payload.get("task_id", "")
                    problem = next((x for x in datasets.get(ds_name, []) if x["task_id"] == task_id), None)
                    if problem is None:
                        return jsonify({"error": f"Không tìm thấy bài toán {task_id} trong {ds_name}."}), 404

                llm = (
                    build_offline_programming_mock(problem, mode, memory_type=memory_type)
                    if offline_mock
                    else _build_client(payload)
                )
                runner = ProgrammingExperimentRunner(
                    llm=llm,
                    max_trials=max_trials,
                    memory_capacity=mem_cap,
                    use_test_generation=flags["use_test_generation"],
                    use_self_reflection=flags["use_self_reflection"],
                    max_generated_tests=max_tests,
                    temperature=temperature,
                    memory_type=memory_type,
                    memory_token_budget=memory_budget,
                    score_threshold=score_threshold,
                    stop_on_stagnation=stop_on_stagnation,
                )
                result = runner.solve(problem)
                int_pass = result["internal_passed"]
                gt_pass = bool(result["gt_passed"])
                if int_pass is None:
                    cm_label = "N/A"
                elif int_pass and gt_pass:
                    cm_label = "TP"
                elif int_pass and not gt_pass:
                    cm_label = "FP"
                elif not int_pass and gt_pass:
                    cm_label = "FN"
                else:
                    cm_label = "TN"

                result["cm_label"] = cm_label
                result["domain"] = "programming"
                result["mode"] = mode
                result["model"] = llm.model
                result["offline_mock"] = offline_mock
                return jsonify(result)

            if domain == "reasoning":
                strategy = payload.get("strategy", "cot_gt_reflexion")
                max_trials = int(payload.get("max_trials", 4))
                mem_cap = int(payload.get("memory_capacity", 3))
                env_mode = payload.get("env_mode", "local")
                if strategy.endswith("_only") and temperature == 0.0:
                    max_trials = 1

                if payload.get("use_custom"):
                    question = (payload.get("custom_question") or "").strip()
                    answer = (payload.get("custom_answer") or "").strip()
                    gt_ctx = (payload.get("custom_context") or "").strip()
                    if not question or not answer:
                        return jsonify({"error": "Vui lòng nhập cả câu hỏi và đáp án chuẩn."}), 400
                    item = {
                        "task_id": "CustomQA/001",
                        "question": question,
                        "answer": answer,
                        "gt_context": gt_ctx,
                        "paragraphs": [{"title": "Context", "text": gt_ctx}] if gt_ctx else [],
                        "benchmark": "hotpotqa",
                    }
                else:
                    task_id = payload.get("task_id", "")
                    item = next((x for x in datasets.get("hotpotqa", []) if x["task_id"] == task_id), None)
                    if item is None:
                        return jsonify({"error": f"Không tìm thấy câu hỏi {task_id} trong HotPotQA."}), 404

                llm = (
                    build_offline_reasoning_mock(item, strategy, memory_type=memory_type)
                    if offline_mock
                    else _build_client(payload)
                )
                runner = ReasoningExperimentRunner(
                    llm=llm,
                    strategy=strategy,
                    max_trials=max_trials,
                    max_consecutive_failures=3,
                    memory_capacity=mem_cap,
                    env_mode=env_mode,
                    temperature=temperature,
                    memory_type=memory_type,
                    memory_token_budget=memory_budget,
                    stop_on_stagnation=stop_on_stagnation,
                )
                if request.accept_mimetypes.best == "application/x-ndjson":
                    return _qa_step_response(item, item["question"], llm, offline_mock, runner)
                result = runner.solve(item)
                result["domain"] = "reasoning"
                result["model"] = llm.model
                result["offline_mock"] = offline_mock
                return jsonify(result)

            return jsonify({"error": f"Unknown domain: {domain}"}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/runs")
    def api_runs():
        return jsonify({"runs": list(saved_runs())})

    @app.route("/api/runs/<path:run_name>/records")
    def api_run_records(run_name: str):
        target = (runs_root / run_name / "records.jsonl").resolve()
        if not target.is_relative_to(runs_root.resolve()) or not target.is_file():
            return jsonify({"error": f"Run records not found: {run_name}"}), 404

        filt = request.args.get("filter", "all")
        records = []
        with target.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))

        def _matches(rec: Dict[str, Any]) -> bool:
            is_prog = "gt_passed" in rec
            passed = bool(rec["gt_passed"]) if is_prog else bool(rec.get("passed"))
            if filt == "passed":
                return passed
            if filt == "failed":
                return not passed
            if filt == "recovered":
                trials = rec.get("trials", [])
                return passed and len(trials) > 1
            if filt == "fp":
                return is_prog and bool(rec.get("internal_passed")) and not bool(rec.get("gt_passed"))
            return True

        filtered = [r for r in records if _matches(r)]
        return jsonify({"run_name": run_name, "total": len(filtered), "records": filtered[:100]})

    @app.route("/api/figures")
    def api_figures():
        files = []
        if figs_root.exists():
            files = sorted(p.name for p in figs_root.glob("*.png"))
        return jsonify({"figures": files})

    @app.route("/api/figures/<path:filename>")
    def api_figure_file(filename: str):
        return send_from_directory(str(figs_root), filename)

    @app.route("/api/memory-report")
    def api_memory_report():
        if not mem_report_file.exists():
            return jsonify({"available": False, "report": None})
        try:
            raw = json.loads(mem_report_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return jsonify({"available": False, "report": None})

        def _strip_records(split_map: Dict[str, Any]) -> Dict[str, Any]:
            cleaned = {}
            for name, stats in (split_map or {}).items():
                cleaned[name] = {k: v for k, v in stats.items() if k != "records"}
            return cleaned

        summary = {
            "benchmark": raw.get("benchmark"),
            "humanevalplus_release": raw.get("humanevalplus_release"),
            "profile": raw.get("profile"),
            "model": raw.get("model"),
            "seed": raw.get("seed"),
            "max_trials": raw.get("max_trials"),
            "memory_capacity": raw.get("memory_capacity"),
            "selected_variant": raw.get("selected_variant"),
            "shared_memory_budget": raw.get("shared_memory_budget"),
            "matched_fifo_accuracy_on_dev": raw.get("matched_fifo_accuracy_on_dev"),
            "dev_count": len(raw.get("dev_ids") or []),
            "test_count": len(raw.get("test_ids") or []),
            "dev": _strip_records(raw.get("dev")),
            "test": _strip_records(raw.get("test")),
            "test_delta": raw.get("test_delta") or {},
        }
        return jsonify({"available": True, "report": summary})

    return app


if __name__ == "__main__":
    app = create_app()
    port = int(os.getenv("PORT", "5000"))
    print(f"Reflexion Workbench running at http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
