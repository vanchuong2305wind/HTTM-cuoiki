"""Aggregate run summaries under results/runs/ into CSV and Markdown tables."""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


def load_summaries(runs_dir: Path) -> List[Dict]:
    items = []
    if not runs_dir.exists():
        return items
    for summary_file in sorted(runs_dir.glob("*/summary.json")):
        with summary_file.open("r", encoding="utf-8") as f:
            items.append(json.load(f))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Reflexion experiment summaries.")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--out-dir", type=str, default="results/tables")
    args = parser.parse_args()

    summaries = load_summaries(Path(args.runs_dir))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not summaries:
        print(f"No summary.json files found in {args.runs_dir}.")
        return

    prog = [s for s in summaries if s.get("task_type") == "programming"]
    reas = [s for s in summaries if s.get("task_type") == "reasoning"]

    if prog:
        df_prog = pd.DataFrame(prog)[
            [
                "benchmark",
                "profile",
                "model",
                "mode",
                "n",
                "pass_at_1",
                "tp_rate",
                "fp_rate",
                "fn_rate",
                "tn_rate",
                "avg_trials",
                "avg_tokens_per_task",
            ]
        ]
        df_prog.to_csv(out_dir / "programming_summary.csv", index=False)
        print("\n=== Programming Summary ===")
        print(df_prog.to_string(index=False))

    if reas:
        df_reas = pd.DataFrame(reas)[
            [
                "benchmark",
                "profile",
                "model",
                "strategy",
                "memory_capacity",
                "n",
                "exact_match",
                "avg_f1",
                "avg_trials",
                "avg_tokens_per_task",
            ]
        ]
        df_reas.to_csv(out_dir / "reasoning_summary.csv", index=False)
        print("\n=== Reasoning Summary ===")
        print(df_reas.to_string(index=False))


if __name__ == "__main__":
    main()
