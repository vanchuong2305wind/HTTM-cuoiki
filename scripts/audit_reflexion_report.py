"""Recompute paired tables and audit saved self-tests offline (no model calls)."""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.programming.sandbox import run_internal_tests

RUN = ROOT / "results/runs/groq_gpt_oss20b_low_humaneval164_20261211_122345"
ARMS = ["base", "reflexion_last", "reflexion_selected"]


def load_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    mapping = {x["task_id"]: x for x in rows}
    assert len(mapping) == len(rows)
    return mapping


def main():
    dataset = ROOT / "data/processed/humaneval.jsonl"
    settings = json.loads((RUN / "settings.json").read_text())
    assert sha256(dataset.read_bytes()).hexdigest() == settings["dataset_sha256"]
    problems = load_rows(dataset)
    records = load_rows(RUN / "reflexion/records.jsonl")
    pairs = json.loads((RUN / "comparison_partial.json").read_text())["paired_records"]
    assert list(records) == [p["task_id"] for p in pairs] == [f"HumanEval/{i}" for i in range(96)]
    groups = {}
    for p in pairs:
        key = p["task_id"]
        rec, problem = records[key], problems[key]
        trials = rec["trials"]
        scored = [t for t in trials if t["eval_result"]["details"].get("per_test")]
        chosen = max(scored, key=lambda t: t["eval_result"]["score"], default=trials[-1])
        assert chosen["trial"] == rec["selected_trial"] == p["selected_trial"]
        assert chosen["output"] == rec["final_code"]
        assert [rec["gt_passed"], rec["plus_passed"]] == p[ARMS[2]]
        assert p["reflexion_tokens"] == rec["total_prompt_tokens"] + rec["total_completion_tokens"]
        tests = rec["generated_tests"]
        ref = problem["prompt"] + problem["canonical_solution"]
        _, _, results = run_internal_tests(ref, tests)
        assert len(results) == len(tests), key
        failed = [i+1 for i, t in enumerate(results) if not t["passed"]]
        groups[key] = dict(n=len(tests), failed=failed,
                           errors=[t["error"].splitlines()[-1] for t in results if not t["passed"]],
                           rounds=len(trials), internal=rec["internal_passed"], **p)
    for name, group in [
        ("all", list(groups.values())),
        *[(f"rounds_{k}", [x for x in groups.values() if x["rounds"] == k]) for k in (1, 2, 3)],
        ("ref_rejected", [x for x in groups.values() if x["failed"]]),
        ("ref_accepted", [x for x in groups.values() if x["n"] and not x["failed"]]),
        ("no_tests", [x for x in groups.values() if not x["n"]]),
    ]:
        if not group:
            continue
        print(name, len(group), "tests", sum(x["n"] for x in group), "failed", sum(len(x["failed"]) for x in group))
        print("rounds", Counter(x["rounds"] for x in group), "errors", Counter(e for x in group for e in x["errors"]))
        print("tokens", [round(mean(x[k] for x in group), 2) for k in ("base_tokens", "reflexion_tokens")])
        for j in (0, 1):
            print(["HE", "HE+"][j], [sum(x[arm][j] for x in group) for arm in ARMS],
                  "base->selection", Counter((x[ARMS[0]][j], x[ARMS[2]][j]) for x in group),
                  "internal->selection", Counter((x["internal"], x[ARMS[2]][j]) for x in group))
    output = ROOT / "results/cache/report_audit.json"
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(groups, indent=2, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
