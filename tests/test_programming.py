import json
import unittest
from pathlib import Path

from src.llm.mock_client import MockLLMClient
from src.programming.agent import ProgrammingExperimentRunner
from src.programming.sandbox import (
    check_code_safety,
    compute_test_confusion_matrix,
    extract_python_code,
    filter_valid_tests,
    run_ground_truth,
    run_internal_tests,
)


SAMPLE_PROBLEM = {
    "task_id": "HumanEval/sample_add",
    "entry_point": "add_pos",
    "benchmark": "humaneval",
    "prompt": 'def add_pos(a: int, b: int) -> int:\n    """Return sum of positive integers among a and b."""\n',
    "test": (
        "def check(candidate):\n"
        "    assert candidate(2, 3) == 5\n"
        "    assert candidate(-1, 4) == 4\n"
        "    assert candidate(-2, -3) == 0\n"
    ),
}


class TestProgrammingSandboxAndAgent(unittest.TestCase):
    def test_filter_valid_tests_ast_and_limit(self):
        raw = """
```python
assert add_pos(1, 2) == 3
assert add_pos(-1, 5) == 5
assert add_pos(1, 2) == 3
assert unrelated(1) == 1
assert add_pos(1, == broken syntax
assert add_pos(0, 0) == 0
```
"""
        tests = filter_valid_tests(raw, entry_point="add_pos", max_tests=2)
        self.assertEqual(len(tests), 2)
        self.assertEqual(tests[0], "assert add_pos(1, 2) == 3")
        self.assertEqual(tests[1], "assert add_pos(-1, 5) == 5")

    def test_sandbox_timeout_and_safety(self):
        infinite_code = "def add_pos(a, b):\n    while True:\n        pass\n"
        ok, feedback, _ = run_internal_tests(infinite_code, ["assert add_pos(1, 2) == 3"], timeout=0.5)
        self.assertFalse(ok)
        self.assertIn("TimeoutError", feedback)

        safe, reason = check_code_safety("import subprocess\ndef f(): subprocess.run(['ls'])")
        self.assertFalse(safe)
        self.assertIn("Disallowed", reason)

    def test_extract_body_and_full_function(self):
        body_code = extract_python_code("return max(a, 0) + max(b, 0)", SAMPLE_PROBLEM["prompt"], "add_pos")
        ok, err = run_ground_truth(body_code, SAMPLE_PROBLEM)
        self.assertTrue(ok, err)

        full_code = extract_python_code(
            "```python\ndef add_pos(a: int, b: int) -> int:\n    return max(a, 0) + max(b, 0)\n```",
            SAMPLE_PROBLEM["prompt"],
            "add_pos",
        )
        ok2, err2 = run_ground_truth(full_code, SAMPLE_PROBLEM)
        self.assertTrue(ok2, err2)

    def test_canonical_solutions_pass_ground_truth(self):
        he_path = Path("data/processed/humaneval.jsonl")
        if he_path.exists():
            with he_path.open(encoding="utf-8") as f:
                for _ in range(5):
                    item = json.loads(f.readline())
                    full = item["prompt"] + item["canonical_solution"]
                    ok, err = run_ground_truth(full, item)
                    self.assertTrue(ok, f"{item['task_id']} failed: {err}")

        mbpp_path = Path("data/processed/mbpp_test.jsonl")
        if mbpp_path.exists():
            with mbpp_path.open(encoding="utf-8") as f:
                for _ in range(5):
                    item = json.loads(f.readline())
                    ok, err = run_ground_truth(item["canonical_solution"], item)
                    self.assertTrue(ok, f"{item['task_id']} failed: {err}")

    def test_reflexion_code_agent_recovers_on_second_trial(self):
        responses = [
            # 1) Test generation
            "```python\nassert add_pos(2, 3) == 5\nassert add_pos(-1, 4) == 4\n```",
            # 2) Trial 0 buggy implementation
            "```python\ndef add_pos(a: int, b: int) -> int:\n    return a + b\n```",
            # 3) Self-reflection
            "My function added negative numbers directly instead of clamping negatives to zero.",
            # 4) Trial 1 fixed implementation
            "```python\ndef add_pos(a: int, b: int) -> int:\n    return max(a, 0) + max(b, 0)\n```",
        ]
        llm = MockLLMClient(responses=responses)
        runner = ProgrammingExperimentRunner(
            llm=llm,
            max_trials=3,
            memory_capacity=1,
            use_test_generation=True,
            use_self_reflection=True,
        )
        res = runner.solve(SAMPLE_PROBLEM)
        self.assertTrue(res["internal_passed"])
        self.assertTrue(res["gt_passed"])
        self.assertEqual(res["num_trials"], 2)
        self.assertEqual(res["num_generated_tests"], 2)

    def test_reflexion_keeps_earlier_code_after_tie_and_regression(self):
        llm = MockLLMClient(
            responses=[
                "assert add_pos(2, 3) == 5\nassert add_pos(-1, 4) == 4\nassert add_pos(0, 0) == 1",
                "def add_pos(a, b):\n    return max(a, 0) + max(b, 0)",
                "Review the failed test.",
                "def add_pos(a, b):\n    return max(a, 0) + max(b, 0) + int((a, b) == (-2, -3))",
                "Review the failed test again.",
                "def add_pos(a, b):\n    return a + b",
            ]
        )
        result = ProgrammingExperimentRunner(llm=llm, max_trials=3).solve(SAMPLE_PROBLEM)

        self.assertEqual([t["eval_result"]["score"] for t in result["trials"]], [2 / 3, 2 / 3, 1 / 3])
        self.assertEqual(result["selected_trial"], 0)
        self.assertEqual(result["final_code"], result["trials"][0]["output"])
        self.assertFalse(result["internal_passed"])
        self.assertTrue(result["gt_passed"])

    def test_ablation_modes_no_test_and_no_reflection(self):
        # no_test: runs all max_trials with reflection even without tests
        llm_no_test = MockLLMClient(
            responses=[
                "```python\ndef add_pos(a, b):\n    return a + b\n```",
                "Check negative inputs.",
                "```python\ndef add_pos(a, b):\n    return max(a, 0) + max(b, 0)\n```",
            ]
        )
        res_nt = ProgrammingExperimentRunner(
            llm=llm_no_test,
            max_trials=2,
            use_test_generation=False,
            use_self_reflection=True,
        ).solve(SAMPLE_PROBLEM)
        self.assertEqual(res_nt["num_trials"], 2)
        self.assertEqual(res_nt["num_generated_tests"], 0)
        self.assertTrue(res_nt["gt_passed"])
        self.assertIsNone(res_nt["internal_passed"])

        # no_reflection: generates tests, skips reflection step
        llm_no_ref = MockLLMClient(
            responses=[
                "assert add_pos(-1, 4) == 4",
                "```python\ndef add_pos(a, b):\n    return a + b\n```",
                "```python\ndef add_pos(a, b):\n    return max(a, 0) + max(b, 0)\n```",
            ]
        )
        res_nr = ProgrammingExperimentRunner(
            llm=llm_no_ref,
            max_trials=2,
            use_test_generation=True,
            use_self_reflection=False,
        ).solve(SAMPLE_PROBLEM)
        self.assertEqual(res_nr["num_trials"], 2)
        self.assertIsNone(res_nr["trials"][0]["reflection"])
        self.assertTrue(res_nr["gt_passed"])

    def test_confusion_matrix_table2_rates(self):
        records = [
            {"internal_passed": True, "gt_passed": True},
            {"internal_passed": True, "gt_passed": True},
            {"internal_passed": True, "gt_passed": True},
            {"internal_passed": True, "gt_passed": False},  # FP
            {"internal_passed": False, "gt_passed": True},  # FN
            {"internal_passed": False, "gt_passed": False},  # TN
            {"internal_passed": None, "gt_passed": True},
            {"internal_passed": False, "gt_passed": False, "num_generated_tests": 0},
        ]
        stats = compute_test_confusion_matrix(records)
        self.assertAlmostEqual(stats["pass_at_1"], 5 / 8)
        self.assertEqual(stats["internal_evaluated"], 6)
        self.assertAlmostEqual(stats["tp_rate"], 0.75)
        self.assertAlmostEqual(stats["fp_rate"], 0.25)
        self.assertAlmostEqual(stats["fn_rate"], 0.50)
        self.assertAlmostEqual(stats["tn_rate"], 0.50)


if __name__ == "__main__":
    unittest.main()
