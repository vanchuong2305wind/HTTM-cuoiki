import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.llm.mock_client import MockLLMClient
from web.app import PAIRED_HUMANEVAL_RUN, create_app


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

    def test_context_demo_sample_exposes_repair_trace(self):
        response = self.client.post("/api/context-demo", json={"sample_id": "library"})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["offline_mock"])
        first, second = data["trials"]
        self.assertEqual((first["answer"], first["passed"]), ("20:00", False))
        self.assertEqual((second["answer"], second["passed"]), ("22:00", True))
        self.assertEqual((first["exact_match"], first["f1"]), (False, 0.0))
        self.assertEqual((second["exact_match"], second["f1"]), (True, 1.0))
        self.assertIn(first["reflection"], second["memory_used"])
        self.assertIn("22:00", data["evidence"])

    def test_custom_context_without_reference_answers_once_without_grading(self):
        model = MockLLMClient(["Finish[18:30]"])
        with patch("web.app.OpenAICompatClient", return_value=model):
            response = self.client.post("/api/context-demo", json={
                "question": "Cửa hàng đóng cửa mấy giờ?",
                "context": "Cửa hàng đóng cửa lúc 18:30.",
                "api_key": "test",
            })
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertFalse(data["offline_mock"])
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(len(data["trials"]), 1)
        self.assertEqual(data["trials"][0]["answer"], "18:30")
        self.assertIsNone(data["trials"][0]["passed"])
        self.assertIsNone(data["trials"][0]["f1"])
        self.assertIn("18:30", model.calls[0][-1]["content"])

    def test_workbench_reads_paired_scores_from_records(self):
        run = self.runs_dir / PAIRED_HUMANEVAL_RUN
        run.mkdir()
        (run / "settings.json").write_text(json.dumps({"n": 164, "model": "demo-model"}), encoding="utf-8")
        report = {
            "n": 2,
            "total_available": 164,
            "paired_records": [
                {"task_id": "HumanEval/0", "base": [True, True], "reflexion_last": [True, False],
                 "reflexion_selected": [True, True], "base_tokens": 100, "reflexion_tokens": 900},
                {"task_id": "HumanEval/1", "base": [False, False], "reflexion_last": [False, False],
                 "reflexion_selected": [True, False], "base_tokens": 200, "reflexion_tokens": 1100},
            ],
        }
        path = run / "comparison_partial.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        page = self.client.get("/workbench")
        self.assertEqual(page.status_code, 200)
        self.assertIn("2/164", page.text)
        self.assertIn("2/2 · 100,0%", page.text)
        self.assertIn("1 000,0", page.text)
        with self.client.get("/api/paired-humaneval") as response:
            self.assertEqual(response.get_json(), report)

        report["n"] = 3
        path.write_text(json.dumps(report), encoding="utf-8")
        self.assertNotIn('id="paired-humaneval"', self.client.get("/workbench").text)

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
