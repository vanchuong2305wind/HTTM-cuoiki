"""CLI runner for HotPotQA reasoning experiments (Section 4.2, Fig. 4, Table 5)."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.llm.factory import load_llm_from_profile
from src.reasoning.agent import ReasoningExperimentRunner
from src.reasoning.metrics import compute_cumulative_success


STRATEGIES = [
    "cot_only",
    "cot_reflexion",
    "cot_gt_only",
    "cot_gt_epm",
    "cot_gt_reflexion",
    "cot_gt_epm_reflexion",
    "react_only",
    "react_reflexion",
]


def _load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Reflexion HotPotQA reasoning benchmarks.")
    parser.add_argument("--data-path", type=str, default="data/processed/hotpotqa_100.jsonl")
    parser.add_argument("--strategy", choices=STRATEGIES, default="cot_gt_reflexion")
    parser.add_argument("--profile", type=str, default="groq_llama8b")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max-trials", type=int, default=4)
    parser.add_argument("--max-consec-fail", type=int, default=3)
    parser.add_argument("--memory-capacity", type=int, default=3)
    parser.add_argument("--memory-type", choices=["fifo", "smart"], default="fifo")
    parser.add_argument("--memory-budget", type=int, default=180)
    parser.add_argument("--stop-on-stagnation", action="store_true")
    parser.add_argument("--cross-task-bank", action="store_true")
    parser.add_argument("--max-react-steps", type=int, default=6)
    parser.add_argument("--env-mode", choices=["local", "wikipedia"], default="local")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    # Single-pass baselines do not need multi-trial retries at temperature 0 unless requested
    max_trials = args.max_trials
    if args.strategy.endswith("_only") and args.temperature == 0.0 and "--max-trials" not in sys.argv:
        max_trials = 1

    items = _load_jsonl(Path(args.data_path))
    if args.limit is not None:
        items = items[: args.limit]

    mem_suffix = f"mem{args.memory_capacity}" if args.memory_type == "fifo" else f"smart{args.memory_budget}"
    run_name = f"hotpot_{args.strategy}_{args.profile}_{mem_suffix}"
    out_dir = Path(args.out_dir or f"results/runs/{run_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "records.jsonl"

    completed: Dict[str, Dict] = {}
    if not args.no_resume and log_path.exists():
        for rec in _load_jsonl(log_path):
            completed[rec["task_id"]] = rec
        if completed:
            print(f"Resuming {run_name}: {len(completed)}/{len(items)} already completed.")

    llm = load_llm_from_profile(args.profile, model_override=args.model)
    bank_path = str(out_dir / "memory_bank.jsonl") if args.cross_task_bank else None
    runner = ReasoningExperimentRunner(
        llm=llm,
        strategy=args.strategy,
        max_trials=max_trials,
        max_consecutive_failures=args.max_consec_fail,
        memory_capacity=args.memory_capacity,
        max_react_steps=args.max_react_steps,
        env_mode=args.env_mode,
        temperature=args.temperature,
        memory_type=args.memory_type,
        memory_token_budget=args.memory_budget,
        stop_on_stagnation=args.stop_on_stagnation,
        memory_bank_path=bank_path,
        use_cross_task_bank=args.cross_task_bank,
    )

    records: List[Dict] = []
    with log_path.open("a", encoding="utf-8") as log_f:
        for item in tqdm(items, desc=run_name):
            tid = item["task_id"]
            if tid in completed:
                records.append(completed[tid])
                continue
            res = runner.solve(item)
            log_f.write(json.dumps(res, ensure_ascii=False) + "\n")
            log_f.flush()
            records.append(res)

    n = len(records)
    em_acc = sum(1 for r in records if r["passed"]) / n if n else 0.0
    avg_f1 = sum(r["best_f1"] for r in records) / n if n else 0.0
    avg_trials = sum(r["num_trials"] for r in records) / n if n else 0.0
    total_p = sum(r["total_prompt_tokens"] for r in records)
    total_c = sum(r["total_completion_tokens"] for r in records)
    avg_tokens = (total_p + total_c) / n if n else 0.0
    eff_per_1k = (em_acc * 100.0) / (avg_tokens / 1000.0) if avg_tokens > 0 else 0.0
    stagnated = sum(1 for r in records if r.get("stop_reason") == "stagnation")
    curve = compute_cumulative_success(records, max_trials=max_trials)

    summary = {
        "run_name": run_name,
        "task_type": "reasoning",
        "benchmark": "hotpotqa",
        "strategy": args.strategy,
        "memory_type": args.memory_type,
        "memory_budget": args.memory_budget if args.memory_type == "smart" else None,
        "stop_on_stagnation": args.stop_on_stagnation,
        "stagnation_stops": stagnated,
        "profile": args.profile,
        "model": llm.model,
        "n": n,
        "max_trials": max_trials,
        "memory_capacity": args.memory_capacity,
        "env_mode": args.env_mode,
        "exact_match": round(em_acc, 4),
        "avg_f1": round(avg_f1, 4),
        "avg_trials": round(avg_trials, 3),
        "cumulative_success": [round(x, 4) for x in curve],
        "total_prompt_tokens": total_p,
        "total_completion_tokens": total_c,
        "avg_tokens_per_task": round(avg_tokens, 1),
        "acc_per_1k_tokens": round(eff_per_1k, 2),
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
