"""Minimalist local Flask web workbench for Reflexion experiments and trace inspection."""

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml
from flask import Flask, jsonify, render_template, request, send_from_directory

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.llm.client import OpenAICompatClient
from src.programming.agent import ProgrammingExperimentRunner
from src.reasoning.agent import CoTActor, ReasoningExperimentRunner
from web.context_samples import CONTEXT_SAMPLES, build_context_sample_mock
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
    return {"n": n, "total": total, "model": model, "rows": rows, "audit": audit}


def create_app(
    runs_dir: Path = None,
    figures_dir: Path = None,
    memory_report_path: Path = None,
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

    @app.route("/")
    def index():
        return render_template("context.html", samples=CONTEXT_SAMPLES)

    @app.route("/results")
    def results_page():
        return render_template("results.html", paired_humaneval=_load_paired_humaneval(runs_root))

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
                    "key_configured": bool(os.getenv(env_name)) or is_local,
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

    def _build_client(payload: Dict[str, Any]):
        profiles = _load_model_profiles()
        profile_name = payload.get("profile", "groq_llama8b")
        if profile_name not in profiles:
            raise ValueError(f"Unknown model profile: {profile_name}")
        spec = profiles[profile_name]
        base_url = spec["base_url"]
        env_name = spec.get("api_key_env", "OPENAI_API_KEY")
        is_local = "localhost" in base_url or "127.0.0.1" in base_url
        # Request-scoped API key takes precedence; never stored on disk
        api_key = (payload.get("api_key") or "").strip() or os.getenv(env_name, "")
        if not api_key and not is_local:
            raise ValueError(
                f"Chưa có API key cho profile '{profile_name}'. Nhập API key vào ô cấu hình hoặc đặt biến môi trường {env_name}."
            )
        model_name = (payload.get("model_override") or "").strip() or spec["model"]
        return OpenAICompatClient(
            model=model_name,
            base_url=base_url,
            api_key=api_key or "ollama",
            api_key_env=env_name,
            cache_path=str(ROOT_DIR / "results" / "cache" / "llm_cache.sqlite"),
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

        fields = sample if sample is not None else payload
        question, context, answer = (fields.get(key, "") for key in ("question", "context", "answer"))
        if not all(isinstance(value, str) for value in (question, context, answer)):
            return jsonify({"error": "Câu hỏi, tài liệu và đáp án cần ở dạng văn bản."}), 400
        question, context, answer = question.strip(), context.strip(), answer.strip()
        if not question or not context:
            return jsonify({"error": "Nhập cả câu hỏi và tài liệu trước khi chạy."}), 400

        task = {
            "task_id": "ContextDemo",
            "question": (
                f"{question}\nChỉ dùng thông tin trong tài liệu đã cho. "
                "Nếu tài liệu thiếu căn cứ, trả lời Chưa đủ thông tin."
            ),
            "gt_context": context,
            "answer": answer,
        }
        try:
            if sample is None:
                profile = payload.get("profile", "groq_gpt_oss20b")
                api_key = payload.get("api_key", "")
                if not isinstance(profile, str) or not isinstance(api_key, str):
                    return jsonify({"error": "Cấu hình mô hình không hợp lệ."}), 400
                llm = _build_client({"profile": profile, "api_key": api_key})
            else:
                llm = build_context_sample_mock(sample)

            if not answer:
                _, prediction, _, _, _ = CoTActor(llm=llm, use_gt_context=True).act(task, memory=[])
                trials = [{
                    "answer": prediction, "passed": None, "exact_match": None, "f1": None,
                    "reflection": None, "memory_used": [],
                }]
            else:
                runner = ReasoningExperimentRunner(llm=llm, strategy="cot_gt_reflexion", max_trials=3)
                result = runner.solve(task)
                trials = [
                    {
                        "answer": trial["output"],
                        "passed": trial["eval_result"]["passed"],
                        "exact_match": trial["eval_result"]["details"]["exact_match"],
                        "f1": trial["eval_result"]["details"]["f1"],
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
            "offline_mock": sample is not None,
            "reference": answer,
            "trials": trials,
            "evidence": sample["evidence"] if sample is not None else "",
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
        items = []
        if runs_root.exists():
            for summary_path in sorted(runs_root.glob("*/summary.json")):
                try:
                    items.append(json.loads(summary_path.read_text(encoding="utf-8")))
                except json.JSONDecodeError:
                    continue
        return jsonify({"runs": items})

    @app.route("/api/runs/<run_name>/records")
    def api_run_records(run_name: str):
        target = (runs_root / run_name / "records.jsonl").resolve()
        if not str(target).startswith(str(runs_root.resolve())) or not target.exists():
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
