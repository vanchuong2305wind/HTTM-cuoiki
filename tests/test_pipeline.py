import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.llm.factory import load_llm_from_profile


class TestConfigsAndReportingPipeline(unittest.TestCase):
    def test_load_local_ollama_profile(self):
        client = load_llm_from_profile("ollama_qwen7b", cache_path=None)
        self.assertIn("localhost:11434", client.base_url)
        self.assertEqual(client.model, "qwen2.5:7b")

    def test_unknown_profile_raises(self):
        with self.assertRaises(ValueError):
            load_llm_from_profile("nonexistent_profile", cache_path=None)

    def test_analyze_and_plot_scripts_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            runs_dir = root / "runs"
            tables_dir = root / "tables"
            figs_dir = root / "figures"

            prog_run = runs_dir / "prog_humaneval_reflexion_mock"
            prog_run.mkdir(parents=True)
            (prog_run / "summary.json").write_text(
                json.dumps(
                    {
                        "run_name": "prog_humaneval_reflexion_mock",
                        "task_type": "programming",
                        "benchmark": "humaneval",
                        "mode": "reflexion",
                        "profile": "mock",
                        "model": "mock-llm",
                        "n": 10,
                        "pass_at_1": 0.9,
                        "tp_rate": 0.95,
                        "fp_rate": 0.05,
                        "fn_rate": 0.2,
                        "tn_rate": 0.8,
                        "use_test_generation": True,
                        "avg_trials": 1.4,
                        "avg_tokens_per_task": 850.0,
                    }
                ),
                encoding="utf-8",
            )

            reas_run = runs_dir / "hotpot_cot_gt_reflexion_mock_mem3"
            reas_run.mkdir(parents=True)
            (reas_run / "summary.json").write_text(
                json.dumps(
                    {
                        "run_name": "hotpot_cot_gt_reflexion_mock_mem3",
                        "task_type": "reasoning",
                        "benchmark": "hotpotqa",
                        "strategy": "cot_gt_reflexion",
                        "profile": "mock",
                        "model": "mock-llm",
                        "memory_capacity": 3,
                        "n": 10,
                        "exact_match": 0.8,
                        "avg_f1": 0.86,
                        "avg_trials": 1.7,
                        "cumulative_success": [0.6, 0.7, 0.8],
                        "avg_tokens_per_task": 1100.0,
                    }
                ),
                encoding="utf-8",
            )

            r1 = subprocess.run(
                [sys.executable, "scripts/analyze_results.py", "--runs-dir", str(runs_dir), "--out-dir", str(tables_dir)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Programming Summary", r1.stdout)
            self.assertTrue((tables_dir / "programming_summary.csv").exists())
            self.assertTrue((tables_dir / "reasoning_summary.csv").exists())

            subprocess.run(
                [sys.executable, "scripts/plot_results.py", "--runs-dir", str(runs_dir), "--out-dir", str(figs_dir)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue((figs_dir / "fig_programming_pass1.png").exists())
            self.assertTrue((figs_dir / "fig_programming_confusion.png").exists())
            self.assertTrue((figs_dir / "fig_hotpotqa_curves.png").exists())
            self.assertTrue((figs_dir / "fig_accuracy_vs_tokens.png").exists())


if __name__ == "__main__":
    unittest.main()
