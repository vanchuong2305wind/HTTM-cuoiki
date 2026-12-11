import json
import tempfile
import unittest
from pathlib import Path

from web.app import create_app


class TestWebWorkbench(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.runs_dir = Path(self.tmpdir.name) / "runs"
        self.figs_dir = Path(self.tmpdir.name) / "figures"
        self.runs_dir.mkdir(parents=True)
        self.figs_dir.mkdir(parents=True)

        # Seed one synthetic saved run to verify /api/runs and record filtering
        sample_run = self.runs_dir / "prog_humaneval_reflexion_mock"
        sample_run.mkdir(parents=True)
        (sample_run / "summary.json").write_text(
            json.dumps(
                {
                    "run_name": "prog_humaneval_reflexion_mock",
                    "task_type": "programming",
                    "benchmark": "humaneval",
                    "mode": "reflexion",
                    "model": "mock",
                    "n": 2,
                    "pass_at_1": 0.5,
                    "tp_rate": 0.5,
                    "fp_rate": 0.5,
                    "fn_rate": 0.0,
                    "tn_rate": 0.0,
                    "avg_trials": 1.5,
                    "avg_tokens_per_task": 400.0,
                }
            ),
            encoding="utf-8",
        )
        with (sample_run / "records.jsonl").open("w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "task_id": "HumanEval/0",
                        "entry_point": "has_close_elements",
                        "internal_passed": True,
                        "gt_passed": True,
                        "num_trials": 2,
                        "final_code": "def has_close_elements(): pass",
                        "trials": [{"trial": 0, "reflection": "fix threshold"}, {"trial": 1, "reflection": None}],
                    }
                )
                + "\n"
            )
            f.write(
                json.dumps(
                    {
                        "task_id": "HumanEval/1",
                        "entry_point": "separate_paren_groups",
                        "internal_passed": True,
                        "gt_passed": False,
                        "num_trials": 1,
                        "final_code": "def separate_paren_groups(): pass",
                        "trials": [{"trial": 0, "reflection": None}],
                    }
                )
                + "\n"
            )

        self.app = create_app(runs_dir=self.runs_dir, figures_dir=self.figs_dir)
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_index_and_config(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Reflexion Workbench", r.data)

        cfg = self.client.get("/api/config").get_json()
        self.assertGreater(len(cfg["profiles"]), 0)
        self.assertEqual(cfg["datasets"]["humaneval"], 164)
        self.assertEqual(cfg["datasets"]["hotpotqa"], 100)

    def test_dataset_browser_and_item_lookup(self):
        res = self.client.get("/api/datasets/humaneval?limit=5&q=HumanEval/0").get_json()
        self.assertGreaterEqual(res["total"], 1)
        self.assertEqual(res["items"][0]["task_id"], "HumanEval/0")

        item = self.client.get("/api/datasets/humaneval/HumanEval/0").get_json()
        self.assertEqual(item["entry_point"], "has_close_elements")

    def test_offline_mock_run_programming_and_reasoning(self):
        resp_prog = self.client.post(
            "/api/run",
            json={
                "domain": "programming",
                "dataset": "humaneval",
                "task_id": "HumanEval/0",
                "mode": "reflexion",
                "max_trials": 3,
                "memory_capacity": 1,
                "offline_mock": True,
            },
        )
        self.assertEqual(resp_prog.status_code, 200)
        data_p = resp_prog.get_json()
        self.assertTrue(data_p["gt_passed"])
        self.assertEqual(data_p["num_trials"], 2)
        self.assertEqual(data_p["cm_label"], "TP")

        resp_qa = self.client.post(
            "/api/run",
            json={
                "domain": "reasoning",
                "task_id": "HotPotQA/000",
                "strategy": "react_reflexion",
                "max_trials": 3,
                "memory_capacity": 3,
                "offline_mock": True,
            },
        )
        self.assertEqual(resp_qa.status_code, 200)
        data_q = resp_qa.get_json()
        self.assertTrue(data_q["passed"])
        self.assertEqual(data_q["num_trials"], 2)

    def test_runs_and_record_filters(self):
        runs = self.client.get("/api/runs").get_json()["runs"]
        self.assertEqual(len(runs), 1)

        rec_fp = self.client.get("/api/runs/prog_humaneval_reflexion_mock/records?filter=fp").get_json()
        self.assertEqual(rec_fp["total"], 1)
        self.assertEqual(rec_fp["records"][0]["task_id"], "HumanEval/1")

        rec_cov = self.client.get("/api/runs/prog_humaneval_reflexion_mock/records?filter=recovered").get_json()
        self.assertEqual(rec_cov["total"], 1)
        self.assertEqual(rec_cov["records"][0]["task_id"], "HumanEval/0")

    def test_evidence_memory_and_memory_report_endpoint(self):
        resp = self.client.post(
            "/api/run",
            json={
                "domain": "programming",
                "dataset": "humaneval",
                "task_id": "HumanEval/0",
                "mode": "reflexion",
                "memory_type": "evidence",
                "memory_budget": 128,
                "max_trials": 3,
                "memory_capacity": 3,
                "offline_mock": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["memory_type"], "evidence")
        self.assertTrue(data["gt_passed"])
        self.assertIn("plus_passed", data)

        report_file = Path(self.tmpdir.name) / "memory_report.json"
        report_file.write_text(
            json.dumps(
                {
                    "benchmark": "HumanEval+",
                    "humanevalplus_release": "v0.1.10",
                    "model": "mock-model",
                    "shared_memory_budget": 128,
                    "dev_ids": ["HumanEval/0"],
                    "test_ids": ["HumanEval/1"],
                    "dev": {},
                    "test": {
                        "fifo": {
                            "humanevalplus_pass_at_1": 0.5,
                            "humaneval_pass_at_1": 0.6,
                            "avg_total_tokens": 900.0,
                            "avg_estimated_memory_tokens": 50.0,
                            "avg_trials": 2.0,
                            "gains_vs_fifo": 0,
                            "losses_vs_fifo": 0,
                            "records": [{"task_id": "HumanEval/1"}],
                        }
                    },
                    "test_delta": {"evidence_vs_fifo_pp": 5.0},
                }
            ),
            encoding="utf-8",
        )
        app2 = create_app(runs_dir=self.runs_dir, figures_dir=self.figs_dir, memory_report_path=report_file)
        rep = app2.test_client().get("/api/memory-report").get_json()
        self.assertTrue(rep["available"])
        self.assertEqual(rep["report"]["shared_memory_budget"], 128)
        self.assertNotIn("records", rep["report"]["test"]["fifo"])


if __name__ == "__main__":
    unittest.main()
