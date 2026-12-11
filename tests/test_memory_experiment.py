import unittest

from scripts.run_memory_experiment import select_variant, split_problems
from src.core.smart_memory import SmartEpisodicMemory
from src.llm.mock_client import MockLLMClient
from src.programming.agent import ProgrammingExperimentRunner
from src.programming.humanevalplus import grade_plus, load_plus_tests


class TestMemoryExperiment(unittest.TestCase):
    def test_evidence_tracks_the_test_named_in_the_reflection_prompt(self):
        model = MockLLMClient([
            "assert f(0) == 0\nassert f(1) == 1\nassert f(2) == 2",
            "def f(x): return 2",
            "ErrorType: boundary\nCause: Zero is missing.\nRule: Handle zero.",
            "def f(x): return 0 if x == 0 else 2",
            "ErrorType: logic\nCause: One is missing.\nRule: Handle one.",
            "def f(x): return x",
        ])
        problem = {"task_id": "demo", "benchmark": "mbpp", "entry_point": "f",
                   "prompt": "def f(x):\n", "test": "assert f(10) == 10"}
        result = ProgrammingExperimentRunner(model, memory_type="evidence", memory_capacity=3).solve(problem)
        self.assertTrue(result["gt_passed"])
        self.assertIn("Focus the Rule on this failing internal test: assert f(0) == 0", model.calls[2][-1]["content"])
        evidence = result["trials"][1]["eval_result"]["details"]["memory_evidence"]
        self.assertEqual(evidence[0]["target_test"], "assert f(0) == 0")
        self.assertTrue(evidence[0]["supported"])
        self.assertIn("Handle zero.", result["trials"][2]["memory_used"][0])
        self.assertNotIn("f(10)", str(model.calls))

    def test_incomplete_or_regressed_suite_cannot_promote_note(self):
        memory = SmartEpisodicMemory()
        memory.add("Rule: Handle zero.", target_test="A")
        before = [{"test": "A", "passed": False}, {"test": "B", "passed": True}]
        after = [{"test": "A", "passed": True}, {"test": "B", "passed": False}]
        self.assertEqual(memory.observe_repair(before, after), [])
        memory.retrieve()
        self.assertEqual(memory.observe_repair(before, after[:1]), [])
        event, = memory.observe_repair(before, after)
        self.assertFalse(event["supported"])
        self.assertEqual(event["regressions"], ["B"])

    def test_plus_fixture_and_root_oracle(self):
        self.assertEqual(len(load_plus_tests()), 164)
        ok, _ = grade_plus("def find_zero(xs): return 0.0", "HumanEval/32", "find_zero")
        self.assertFalse(ok)
        self.assertTrue(grade_plus("def add(x, y): return x + y", "HumanEval/53", "add")[0])

    def test_dev_selection_and_split(self):
        tasks = [{"task_id": key} for key in load_plus_tests()]
        dev, test = split_problems(tasks, 32, 42)
        self.assertEqual((len(dev), len(test)), (32, 132))
        self.assertFalse({p["task_id"] for p in dev} & {p["task_id"] for p in test})
        scores = {name: {"correct": correct, "avg_total_tokens": cost} for name, correct, cost in
                  [("fifo", 10, 150), ("smart_64", 9, 70), ("smart_128", 10, 100)]}
        self.assertEqual(select_variant(scores), "smart_128")
