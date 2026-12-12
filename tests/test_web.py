import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.llm.mock_client import MockLLMClient
from src.llm.client import LLMRateLimitError
from src.core.types import LLMResponse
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

        self.keys_path = Path(self.tmpdir.name) / "groq.sqlite"
        self.app = create_app(runs_dir=self.runs_dir, figures_dir=self.figs_dir, groq_keys_path=self.keys_path)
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

    def test_saved_keys_power_live_sample_and_can_be_removed(self):
        first = "gsk_" + "a" * 52
        second = "gsk_" + "b" * 52
        token = re.search(r'name="token" value="([^"]+)"', self.client.get("/keys").text)[1]
        for key in (first, second, first):
            response = self.client.post("/keys", data={"action": "add", "token": token, "api_key": key})
            self.assertEqual(response.status_code, 303)
        page = self.client.get("/keys").text
        self.assertIn("Khóa đã lưu (2)", page)
        self.assertNotIn(first, page)
        self.assertNotIn(second, page)
        with patch.dict("os.environ", {"GROQ_API_KEY": ""}), patch("web.app.OpenAICompatClient") as make_client:
            make_client.return_value = MockLLMClient([
                "Finish[22:00]",
                '{"status":"accept","reason":"Khớp lịch tuần thi.","quote":"thư viện mở đến 22:00"}',
            ], model="test-llm")
            result = self.client.post("/api/context-demo", json={"sample_id": "library", "live": True}).get_json()
            self.assertFalse(result["offline_mock"])
            self.assertEqual(result["reference"], "")
            self.assertEqual(result["trials"][0]["review"], "accept")
            self.assertEqual(make_client.call_args.kwargs["api_key"], first)
            self.assertEqual(make_client.call_args.kwargs["fallback_api_keys"], [second])
            self.assertIsNone(make_client.call_args.kwargs["cache_path"])
        self.assertEqual(self.client.post("/keys", data={"action": "remove", "key_id": 1}).status_code, 403)
        self.client.post("/keys", data={"action": "remove", "token": token, "key_id": 1})
        self.assertIn("Khóa đã lưu (1)", self.client.get("/keys").text)

    def test_custom_context_uses_evidence_to_review_and_repair(self):
        model = MockLLMClient([
            "Finish[18:00]",
            '{"status":"accept","reason":"Khớp tài liệu.","quote":"Cửa hàng đóng cửa lúc 18:00."}',
            "Kiểm tra lại giờ đóng cửa trong tài liệu.",
            "Finish[18:30]",
            '{"status":"accept","reason":"Khớp tài liệu.","quote":"Cửa hàng đóng cửa lúc 18:30."}',
        ])
        with patch("web.app.OpenAICompatClient", return_value=model):
            response = self.client.post("/api/context-demo", json={
                "question": "Cửa hàng đóng cửa mấy giờ?",
                "context": "Cửa hàng đóng cửa lúc 18:30.",
                "api_key": "test",
            })
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertFalse(data["offline_mock"])
        self.assertEqual(len(model.calls), 5)
        first, second = data["trials"]
        self.assertEqual(first["review"], "revise")
        self.assertIn("trích dẫn", first["feedback"])
        self.assertIn(first["feedback"], model.calls[2][-1]["content"])
        self.assertIn(first["reflection"], second["memory_used"])
        self.assertEqual(second["answer"], "18:30")
        self.assertEqual(second["review"], "accept")
        self.assertIsNone(second["exact_match"])
        self.assertIsNone(second["f1"])

    def test_document_demo_preserves_steps_and_does_not_accept_an_abstention_as_an_answer(self):
        document = "n là lập phương khi tồn tại số nguyên k sao cho k³ = n."
        solution = "1. Tìm số nguyên k gần căn bậc ba của n nhất.\n2. Kiểm tra chính xác k³ = n."
        review = json.dumps({"status": "accept", "reason": "Có căn cứ.", "quote": document})
        model = MockLLMClient(["Chưa đủ thông tin.", review, "Hãy dùng định nghĩa để suy ra phép kiểm tra.", solution, review])
        with patch("web.app.OpenAICompatClient", return_value=model):
            response = self.client.post("/api/context-demo", json={
                "question": "Làm sao kiểm tra n có phải số lập phương không?",
                "context": document,
                "api_key": "test",
            })
        self.assertEqual(response.status_code, 200)
        first, second = response.get_json()["trials"]
        self.assertEqual(first["review"], "revise")
        self.assertEqual(second["answer"], solution)
        self.assertEqual(second["review"], "accept")

    def test_cube_answer_with_unbounded_floating_point_recipe_requires_revision(self):
        document = "n là lập phương khi tồn tại số nguyên k sao cho k³ = n."
        approximate = "Dùng k = round(abs(n) ** (1/3)), rồi so sánh k³ với |n|."
        exact = "Dùng tìm kiếm nhị phân trên số nguyên để tìm k sao cho k³ = |n|."
        verdict = json.dumps({"status": "accept", "reason": "Suy ra từ định nghĩa.", "source_id": 1})
        model = MockLLMClient([approximate, "Tìm kiếm nhị phân và tính luỹ thừa bằng số nguyên.", exact, verdict])
        with patch("web.app.OpenAICompatClient", return_value=model):
            response = self.client.post("/api/context-demo", json={
                "question": "Làm sao kiểm tra một số nguyên có phải là lập phương không?",
                "context": document, "api_key": "test",
            })
        self.assertEqual(response.status_code, 200)
        first, last = response.get_json()["trials"]
        self.assertEqual(first["review"], "revise")
        self.assertIn("999999999999999", first["feedback"])
        self.assertIn(first["feedback"], model.calls[1][-1]["content"])
        self.assertEqual(last["review"], "accept")
        self.assertEqual(last["answer"], exact)

    def test_stream_yields_pipeline_outputs_before_next_model_call(self):
        model = MockLLMClient(["Finish[A]", "Đọc lại lịch.", "Finish[B]"])
        with patch("web.app.OpenAICompatClient", return_value=model):
            with self.client.post("/api/context-demo", json={"question": "Ca nào?", "context": "Ca B.", "answer": "B", "api_key": "test"},
                                  headers={"Accept": "application/x-ndjson"}, buffered=False) as response:
                steps = (json.loads(chunk) for chunk in response.response)
                self.assertEqual(next(steps)["kind"], "input")
                self.assertEqual(len(model.calls), 0)
                self.assertEqual(next(steps)["answer"], "A")
                self.assertFalse(next(steps)["passed"])
                self.assertEqual(len(model.calls), 1)
                note = next(steps)["text"]
                self.assertEqual(next(steps)["notes"], [note])
                self.assertEqual(len(model.calls), 2)
                self.assertEqual(next(steps)["answer"], "B")
                self.assertTrue(next(steps)["passed"])
                self.assertEqual(next(steps)["reason"], "passed")
                self.assertEqual(list(steps), [])

    def test_stream_self_review_and_react_actions(self):
        headers = {"Accept": "application/x-ndjson"}
        model = MockLLMClient(["Finish[B]", '{"status":"accept","reason":"Câu trả lời khớp tài liệu.","quote":"Ca B."}'])
        with patch("web.app.OpenAICompatClient", return_value=model):
            response = self.client.post("/api/context-demo", headers=headers,
                                        json={"question": "Ca nào?", "context": "Ca B.", "api_key": "test"})
            steps = [json.loads(line) for line in response.data.splitlines()]
        self.assertEqual([s["kind"] for s in steps], ["input", "answer", "grade", "done"])
        self.assertEqual(steps[2]["details"]["review"], "accept")
        self.assertTrue(steps[2]["details"]["has_context"])
        self.assertFalse(steps[0]["search_web"])
        self.assertNotIn("exact_match", steps[2]["details"])
        self.assertTrue(steps[-1]["self_review"])
        response = self.client.post("/api/run", headers=headers, json={
            "domain": "reasoning", "task_id": "HotPotQA/000", "strategy": "react_reflexion", "offline_mock": True,
        })
        steps = [json.loads(line) for line in response.data.splitlines()]
        self.assertEqual(steps[0]["context"], "")
        self.assertTrue(steps[0]["offline"])
        self.assertEqual([(s["trial"], s["action"]) for s in steps if s["kind"] == "lookup"],
                         [(1, "Search"), (2, "Search"), (2, "Search"), (2, "Lookup")])
        self.assertEqual(steps[-1]["reason"], "passed")

    def test_custom_question_without_context_automatically_searches_web(self):
        source = {"title": "Match report", "url": "https://example.org/report",
                  "text": "Spain won the final against Argentina."}
        model = MockLLMClient([
            "Finish[Spain]",
            '{"status":"accept","reason":"Căn cứ vào báo cáo.","quote":"Spain won the final against Argentina."}',
        ])
        with patch.object(model, "search_web", create=True, return_value=LLMResponse("", sources=[source])) as search:
            with patch("web.app.OpenAICompatClient", return_value=model):
                response = self.client.post("/api/context-demo",
                                            headers={"Accept": "application/x-ndjson"},
                                            json={"question": "Who won the final?", "context": "  ", "api_key": "test"})
                steps = [json.loads(line) for line in response.data.splitlines()]
            search.assert_called_once_with("Who won the final?")
        self.assertEqual([event["kind"] for event in steps], ["input", "sources", "answer", "grade", "done"])
        self.assertEqual(steps[1]["sources"], [source])
        self.assertEqual(steps[3]["details"]["quote"], source["text"])
        self.assertIn(source["text"], model.calls[0][-1]["content"])

    def test_question_without_context_reports_no_web_sources(self):
        model = MockLLMClient([])
        with patch.object(model, "search_web", create=True, return_value=LLMResponse("")) as search:
            with patch("web.app.OpenAICompatClient", return_value=model):
                response = self.client.post("/api/context-demo", json={
                    "question": "Thủ đô Việt Nam là gì?", "api_key": "test",
                })
        self.assertEqual(response.status_code, 422)
        search.assert_called_once_with("Thủ đô Việt Nam là gì?")
        self.assertEqual(model.calls, [])

    def test_programming_demo_streams_a_dataset_task_through_standard_grading(self):
        page = self.client.get("/demo/humaneval").text
        for task in ("HumanEval/77", "HumanEval/64", "HumanEval/123"):
            self.assertIn(f'value="{task}"', page)
        self.assertEqual(self.client.post("/api/demo/humaneval", json={"task_id": "HumanEval/0"}).status_code, 400)

        solution = (
            "def iscube(a):\n"
            "    a = abs(a)\n"
            "    lo, hi = 0, a\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        value = mid ** 3\n"
            "        if value == a:\n"
            "            return True\n"
            "        if value < a:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return False\n"
        )
        model = MockLLMClient([
            "assert iscube(-8) is True",
            "def iscube(a):\n    return False",
            "ErrorType: logic\nCause: Returns false for negative cubes.\nRule: Check the magnitude.",
            solution,
        ])
        with patch.dict("os.environ", {"GROQ_API_KEY": "test"}), patch("web.app.OpenAICompatClient", return_value=model):
            response = self.client.post("/api/demo/humaneval", json={
                "task_id": "HumanEval/77", "memory_type": "evidence",
            }, buffered=True)
        events = [json.loads(line) for line in response.data.splitlines()]
        self.assertEqual([(event["phase"], event.get("trial")) for event in events if event["kind"] == "progress"], [
            ("test_pack", None), ("solution", 1), ("test_grade", 1), ("reflection", 1),
            ("solution", 2), ("test_grade", 2), ("standard", None), ("plus", None),
        ])
        steps = [event for event in events if event["kind"] != "progress"]
        self.assertEqual([step["kind"] for step in steps], [
            "input", "test_pack", "solution", "test_grade", "reflection", "memory",
            "solution", "test_grade", "submission", "done",
        ])
        self.assertEqual(steps[0]["task_id"], "HumanEval/77")
        self.assertEqual(steps[3]["passed"], 0)
        self.assertTrue(steps[5]["notes"])
        self.assertTrue(steps[7]["evidence"][0]["supported"])
        self.assertEqual(steps[-2]["trial"], 2)
        self.assertTrue(steps[-1]["standard_passed"])
        self.assertTrue(steps[-1]["plus_passed"])

    def test_programming_demo_reports_provider_cooldown(self):
        model = MockLLMClient()
        with patch.dict("os.environ", {"GROQ_API_KEY": "test"}), patch("web.app.OpenAICompatClient", return_value=model):
            with patch.object(model, "chat", side_effect=LLMRateLimitError(40)):
                response = self.client.post("/api/demo/humaneval", json={"task_id": "HumanEval/123"}, buffered=True)
        events = [json.loads(line) for line in response.data.splitlines()]
        self.assertEqual([event["kind"] for event in events], ["input", "progress", "error"])
        self.assertIn("429", events[-1]["message"])
        self.assertIn("40 giây", events[-1]["message"])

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
        comparison = self.client.get("/results").text
        self.assertIn("+50,0 đ.%", comparison)
        self.assertIn("+10,9 đ.%", comparison)
        self.assertIn("Sai → đúng (1) · HumanEval/1", comparison)
        self.assertIn("Đúng → sai (0)", comparison)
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

    def test_hotpot_presentation_uses_selected_dataset_question(self):
        page = self.client.get("/hotpotqa?task=HotPotQA/099")
        self.assertIn('data-task="HotPotQA/099"', page.text)
        self.assertEqual(self.client.get("/hotpotqa?task=unknown").status_code, 404)
        result = self.client.post("/api/run", json={
            "domain": "reasoning", "strategy": "react_reflexion", "offline_mock": True,
            "task_id": "HotPotQA/099", "memory_type": "smart", "memory_budget": 128,
        }).get_json()
        item = self.client.get("/api/datasets/hotpotqa/HotPotQA/099").get_json()
        self.assertEqual(result["final_answer"], item["answer"])
        self.assertIn("Search[" + item["supporting_titles"][0] + "]", result["trials"][0]["trajectory"])
        self.assertIn("Lookup[", result["trials"][1]["trajectory"])
        self.assertTrue(result["trials"][1]["memory_used"])

    def test_nested_run_opens_using_directory_instead_of_summary_label(self):
        run = self.runs_dir / "experiment" / "base"
        run.mkdir(parents=True)
        (run / "summary.json").write_text('{"run_name":"base-model"}', encoding="utf-8")
        (run / "records.jsonl").write_text('{"task_id":"example","passed":true}', encoding="utf-8")
        runs = self.client.get("/api/runs").get_json()["runs"]
        entry = next(r for r in runs if r["run_name"] == "base-model")
        result = self.client.get("/api/runs/" + entry["run_path"] + "/records").get_json()
        self.assertEqual(result["records"][0]["task_id"], "example")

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
