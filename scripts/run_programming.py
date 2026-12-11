"""CLI runner for HumanEval and MBPP programming experiments (Tables 1, 2, 3)."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm

# Allow running directly as `python scripts/run_programming.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.llm.factory import load_llm_from_profile
from src.programming.agent import ProgrammingExperimentRunner
from src.programming.sandbox import compute_test_confusion_matrix


MODE_PRESETS = {
    "base": {"max_trials": 1, "use_test_generation": False, "use_self_reflection": False},
    "no_test": {"max_trials": 3, "use_test_generation": False, "use_self_reflection": True},
    "no_reflection": {"max_trials": 3, "use_test_generation": True, "use_self_reflection": False},
    "reflexion": {"max_trials": 3, "use_test_generation": True, "use_self_reflection": True},
}

DEFAULT_DATA = {
    "humaneval": "data/processed/humaneval.jsonl",
    "mbpp": "data/processed/mbpp_test.jsonl",
}


def _load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Reflexion programming benchmarks.")
    parser.add_argument("--benchmark", choices=["humaneval", "mbpp"], default="humaneval")
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--mode", choices=list(MODE_PRESETS.keys()), default="reflexion")
    parser.add_argument("--profile", type=str, default="groq_llama8b")
    parser.add_argument("--model", type=str, default=None, help="Optional model name override")
    parser.add_argument("--max-trials", type=int, default=None)
    parser.add_argument("--max-tests", type=int, default=6)
    parser.add_argument("--memory-capacity", type=int, default=1)
    parser.add_argument("--memory-type", choices=["fifo", "smart", "evidence"], default="fifo")
    parser.add_argument("--memory-budget", type=int, default=180, help="Max token budget for smart memory")
    parser.add_argument("--score-threshold", type=float, default=None, help="Optional internal test pass-ratio threshold tau")
    parser.add_argument("--stop-on-stagnation", action="store_true")
    parser.add_argument("--cross-task-bank", action="store_true", help="Share smart memory lessons across tasks")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None, help="Run only first N problems")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    preset = dict(MODE_PRESETS[args.mode])
    if args.max_trials is not None:
        preset["max_trials"] = args.max_trials

    data_path = Path(args.data_path or DEFAULT_DATA[args.benchmark])
    problems = _load_jsonl(data_path)
    if args.limit is not None:
        problems = problems[: args.limit]

    mem_suffix = "" if args.memory_type == "fifo" else f"_{args.memory_type}{args.memory_budget}"
    run_name = f"prog_{args.benchmark}_{args.mode}_{args.profile}{mem_suffix}"
    out_dir = Path(args.out_dir or f"results/runs/{run_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "records.jsonl"

    completed: Dict[str, Dict] = {}
    if not args.no_resume and log_path.exists():
        for rec in _load_jsonl(log_path):
            completed[rec["task_id"]] = rec
        if completed:
            print(f"Resuming {run_name}: {len(completed)}/{len(problems)} already completed.")

    llm = load_llm_from_profile(args.profile, model_override=args.model)
    bank_path = str(out_dir / "memory_bank.jsonl") if args.cross_task_bank else None
    runner = ProgrammingExperimentRunner(
        llm=llm,
        max_trials=preset["max_trials"],
        memory_capacity=args.memory_capacity,
        use_test_generation=preset["use_test_generation"],
        use_self_reflection=preset["use_self_reflection"],
        max_generated_tests=args.max_tests,
        temperature=args.temperature,
        memory_type=args.memory_type,
        memory_token_budget=args.memory_budget,
        score_threshold=args.score_threshold,
        stop_on_stagnation=args.stop_on_stagnation,
        memory_bank_path=bank_path,
        use_cross_task_bank=args.cross_task_bank,
    )

    records: List[Dict] = []
    with log_path.open("a", encoding="utf-8") as log_f:
        for prob in tqdm(problems, desc=run_name):
            tid = prob["task_id"]
            if tid in completed:
                records.append(completed[tid])
                continue
            res = runner.solve(prob)
            log_f.write(json.dumps(res, ensure_ascii=False) + "\n")
            log_f.flush()
            records.append(res)

    cm = compute_test_confusion_matrix(records)
    plus_scores = [r["plus_passed"] for r in records if "plus_passed" in r]
    total_p = sum(r["total_prompt_tokens"] for r in records)
    total_c = sum(r["total_completion_tokens"] for r in records)
    avg_trials = sum(r["num_trials"] for r in records) / len(records) if records else 0.0
    avg_tokens = (total_p + total_c) / len(records) if records else 0.0
    eff_per_1k = (cm["pass_at_1"] * 100.0) / (avg_tokens / 1000.0) if avg_tokens > 0 else 0.0
    stagnated = sum(1 for r in records if r.get("stop_reason") == "stagnation")

    summary = {
        "run_name": run_name,
        "task_type": "programming",
        "benchmark": args.benchmark,
        "humanevalplus_n": len(plus_scores),
        "humanevalplus_pass_at_1": sum(plus_scores) / len(plus_scores) if plus_scores else None,
        "mode": args.mode,
        "memory_type": args.memory_type,
        "memory_budget": args.memory_budget if args.memory_type != "fifo" else None,
        "stop_on_stagnation": args.stop_on_stagnation,
        "stagnation_stops": stagnated,
        "profile": args.profile,
        "model": llm.model,
        "reasoning_effort": llm.reasoning_effort,
        "max_trials": preset["max_trials"],
        "max_tests": args.max_tests,
        "memory_capacity": args.memory_capacity,
        "use_test_generation": preset["use_test_generation"],
        "use_self_reflection": preset["use_self_reflection"],
        "avg_trials": round(avg_trials, 3),
        "total_prompt_tokens": total_p,
        "total_completion_tokens": total_c,
        "avg_tokens_per_task": round(avg_tokens, 1),
        "acc_per_1k_tokens": round(eff_per_1k, 2),
        **cm,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
