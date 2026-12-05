"""Generate publication-ready figures (300 DPI) from experiment summaries in results/runs/."""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "savefig.dpi": 300,
    }
)


def load_summaries(runs_dir: Path) -> List[Dict]:
    if not runs_dir.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(runs_dir.glob("*/summary.json"))]


def plot_programming(prog: List[Dict], out_dir: Path) -> None:
    if not prog:
        return

    # 1) Pass@1 bar chart grouped by (benchmark, profile) across modes
    labels = [f"{r['benchmark']}\n{r['mode']}\n({r['profile']})" for r in prog]
    scores = [r["pass_at_1"] * 100.0 for r in prog]

    fig, ax = plt.subplots(figsize=(max(6, len(prog) * 1.4), 4.5))
    bars = ax.bar(range(len(prog)), scores, color="#2b6cb0", width=0.55)
    ax.set_xticks(range(len(prog)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Pass@1 Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Programming Pass@1 Across Benchmarks and Ablations")
    for bar, val in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_programming_pass1.png")
    plt.close(fig)

    # 2) Internal test-suite reliability (TP/FP and FN/TN) matching Table 2
    tested = [r for r in prog if r.get("use_test_generation")]
    if tested:
        x = np.arange(len(tested))
        width = 0.35
        fig, ax = plt.subplots(figsize=(max(6, len(tested) * 1.6), 4.5))
        ax.bar(x - width / 2, [r["tp_rate"] for r in tested], width, label="TP (tests pass, sol pass)", color="#2f855a")
        ax.bar(
            x - width / 2,
            [r["fp_rate"] for r in tested],
            width,
            bottom=[r["tp_rate"] for r in tested],
            label="FP (tests pass, sol fail)",
            color="#c53030",
        )
        ax.bar(x + width / 2, [r["tn_rate"] for r in tested], width, label="TN (tests fail, sol fail)", color="#4a5568")
        ax.bar(
            x + width / 2,
            [r["fn_rate"] for r in tested],
            width,
            bottom=[r["tn_rate"] for r in tested],
            label="FN (tests fail, sol pass)",
            color="#dd6b20",
        )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r['benchmark']}-{r['mode']}\n({r['profile']})" for r in tested], fontsize=8)
        ax.set_ylabel("Conditional Proportion")
        ax.set_ylim(0, 1.15)
        ax.set_title("Self-Generated Unit Test Suite Reliability (Table 2 Metrics)")
        ax.legend(loc="upper right", fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_programming_confusion.png")
        plt.close(fig)


def plot_reasoning(reas: List[Dict], out_dir: Path) -> None:
    if not reas:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in reas:
        curve = r.get("cumulative_success") or []
        if not curve:
            continue
        xs = list(range(len(curve)))
        ys = [v * 100.0 for v in curve]
        ax.plot(xs, ys, marker="o", linewidth=2, label=f"{r['strategy']} ({r['profile']}, mem={r['memory_capacity']})")

    ax.set_xlabel("Trial Number")
    ax.set_ylabel("Cumulative Solved (%)")
    ax.set_ylim(0, 105)
    ax.set_title("HotPotQA Cumulative Success Rate Across Trials")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_hotpotqa_curves.png")
    plt.close(fig)


def plot_accuracy_vs_tokens(summaries: List[Dict], out_dir: Path) -> None:
    points = []
    for s in summaries:
        acc = s.get("pass_at_1") if s.get("task_type") == "programming" else s.get("exact_match")
        toks = s.get("avg_tokens_per_task", 0.0)
        if acc is not None and toks > 0:
            points.append((toks, acc * 100.0, s["run_name"]))
    if not points:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for toks, acc, name in points:
        ax.scatter(toks, acc, s=60)
        ax.annotate(name, (toks, acc), textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xlabel("Average Total Tokens per Task")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs Token Cost Trade-off")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_accuracy_vs_tokens.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Reflexion experiment figures.")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--out-dir", type=str, default="results/figures")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = load_summaries(Path(args.runs_dir))
    if not summaries:
        print(f"No summaries found in {args.runs_dir}.")
        return

    prog = [s for s in summaries if s.get("task_type") == "programming"]
    reas = [s for s in summaries if s.get("task_type") == "reasoning"]
    plot_programming(prog, out_dir)
    plot_reasoning(reas, out_dir)
    plot_accuracy_vs_tokens(summaries, out_dir)
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
