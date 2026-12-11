"""Tune Reflexion memory on a development split and compare it on held-out HumanEval tasks."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.llm.client import BaseLLMClient
from src.llm.factory import load_llm_from_profile
from src.programming.agent import ProgrammingExperimentRunner
from src.programming.humanevalplus import DATA_REVISION, load_plus_tests


VARIANTS = {
    "fifo": {"memory_type": "fifo"},
    "smart_64": {"memory_type": "smart", "memory_token_budget": 64},
    "smart_128": {"memory_type": "smart", "memory_token_budget": 128},
    "evidence_64": {"memory_type": "evidence", "memory_token_budget": 64},
    "evidence_128": {"memory_type": "evidence", "memory_token_budget": 128},
}


def split_problems(problems: List[Dict], dev_size: int, seed: int) -> Tuple[List[Dict], List[Dict]]:
    ordered = sorted(problems, key=lambda problem: problem["task_id"])
    if not 0 < dev_size < len(ordered):
        raise ValueError("Development size must leave at least one task in both splits.")
    if len({problem["task_id"] for problem in ordered}) != len(ordered):
        raise ValueError("HumanEval task IDs must be unique.")
    random.Random(seed).shuffle(ordered)
    return ordered[:dev_size], ordered[dev_size:]


def evaluate_split(problems: List[Dict], names: List[str], llm: BaseLLMClient, label: str) -> Dict:
    results = {}
    for name in names:
        runner = ProgrammingExperimentRunner(llm=llm, max_trials=4, memory_capacity=3, **VARIANTS[name])
        records = [runner.solve(problem) for problem in tqdm(problems, desc=f"{label} {name}")]
        tokens = sum(record["total_prompt_tokens"] + record["total_completion_tokens"] for record in records)
        baseline = results["fifo"]["records"] if name != "fifo" else records
        for old, new in zip(baseline, records):
            if (old["task_id"] != new["task_id"] or old["generated_tests"] != new["generated_tests"]
                    or old["trials"][0]["output"] != new["trials"][0]["output"]):
                raise ValueError(f"Unpaired initial conditions for {new['task_id']}")
        correct = sum(record["plus_passed"] for record in records)
        n = len(records)
        results[name] = {
            "correct": correct,
            "humanevalplus_pass_at_1": correct / n,
            "humaneval_pass_at_1": sum(record["gt_passed"] for record in records) / n,
            "avg_total_tokens": tokens / n,
            "avg_estimated_memory_tokens": sum(record["estimated_memory_tokens_total"] for record in records) / n,
            "avg_trials": sum(record["num_trials"] for record in records) / n,
            "threshold_stops": sum(record["stop_reason"] == "score_threshold" for record in records),
            "stagnation_stops": sum(record["stop_reason"] == "stagnation" for record in records),
            "gains_vs_fifo": sum(new["plus_passed"] and not old["plus_passed"] for old, new in zip(baseline, records)),
            "losses_vs_fifo": sum(old["plus_passed"] and not new["plus_passed"] for old, new in zip(baseline, records)),
            "records": records,
        }
    return results


def select_variant(dev_results: Dict) -> str:
    fifo_correct = dev_results["fifo"]["correct"]
    candidates = {name: result for name, result in dev_results.items() if name != "fifo"}
    eligible = [name for name, result in candidates.items() if result["correct"] >= fifo_correct]
    if eligible:
        return min(eligible, key=lambda name: (candidates[name]["avg_total_tokens"], -candidates[name]["correct"]))
    return min(candidates, key=lambda name: (-candidates[name]["correct"], candidates[name]["avg_total_tokens"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="A model profile from configs/models.yaml")
    parser.add_argument("--model", help="Override the model ID in the profile")
    parser.add_argument("--dev-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("results/memory_experiment"))
    args = parser.parse_args()

    dataset = Path(__file__).resolve().parents[1] / "data/processed/humaneval.jsonl"
    dataset_bytes = dataset.read_bytes()
    problems = [json.loads(line) for line in dataset_bytes.decode("utf-8").splitlines() if line.strip()]
    dev, held_out = split_problems(problems, args.dev_size, args.seed)
    llm = load_llm_from_profile(args.profile, model_override=args.model, cache_path=str(args.out_dir / "llm_cache.sqlite"))

    if set(load_plus_tests()) != {problem["task_id"] for problem in problems}:
        raise ValueError("HumanEval and HumanEval+ must use the same task IDs")
    dev_results = evaluate_split(dev, ["fifo", "smart_64", "smart_128"], llm, "dev")
    if any(result["avg_total_tokens"] <= 0 for result in dev_results.values()):
        raise RuntimeError("The endpoint must report token usage to compare memory variants.")
    selected = select_variant(dev_results)
    budget = VARIANTS[selected]["memory_token_budget"]
    evidence = f"evidence_{budget}"
    held_out_results = evaluate_split(held_out, ["fifo", selected, evidence], llm, "test")
    if any(result["avg_total_tokens"] <= 0 for result in held_out_results.values()):
        raise RuntimeError("The endpoint must report token usage to compare memory variants.")

    fifo = held_out_results["fifo"]
    smart = held_out_results[selected]
    proposed = held_out_results[evidence]
    report = {
        "benchmark": "HumanEval+",
        "humanevalplus_release": DATA_REVISION,
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "profile": args.profile,
        "model": llm.model,
        "seed": args.seed,
        "max_trials": 4,
        "memory_capacity": 3,
        "temperature": 0.0,
        "variants": VARIANTS,
        "selected_variant": selected,
        "shared_memory_budget": budget,
        "matched_fifo_accuracy_on_dev": dev_results[selected]["correct"] >= dev_results["fifo"]["correct"],
        "dev_ids": [problem["task_id"] for problem in dev],
        "test_ids": [problem["task_id"] for problem in held_out],
        "dev": dev_results,
        "test": held_out_results,
        "test_delta": {
            "evidence_vs_fifo_pp": (proposed["humanevalplus_pass_at_1"] - fifo["humanevalplus_pass_at_1"]) * 100,
            "evidence_vs_smart_pp": (proposed["humanevalplus_pass_at_1"] - smart["humanevalplus_pass_at_1"]) * 100,
            "evidence_vs_fifo_tokens": proposed["avg_total_tokens"] - fifo["avg_total_tokens"],
            "evidence_vs_smart_tokens": proposed["avg_total_tokens"] - smart["avg_total_tokens"],
            "gains_vs_smart": sum(a["plus_passed"] and not b["plus_passed"] for a,b in zip(proposed["records"], smart["records"])),
            "losses_vs_smart": sum(b["plus_passed"] and not a["plus_passed"] for a,b in zip(proposed["records"], smart["records"])),
        },
    }
    report_path = args.out_dir / "memory_report.json"
    temp_path = report_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(report_path)
    for name, result in held_out_results.items():
        print(f"{name}: HumanEval+={result['humanevalplus_pass_at_1']:.2%}, "
              f"HumanEval={result['humaneval_pass_at_1']:.2%}, tokens/task={result['avg_total_tokens']:.1f}")
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
