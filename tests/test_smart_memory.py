import tempfile
import unittest
from pathlib import Path
from typing import Any, List, Optional, Tuple

from src.core.reflexion import BaseActor, BaseEvaluator, BaseReflector, ReflexionRunner
from src.core.smart_memory import SmartEpisodicMemory, estimate_tokens, parse_structured_reflection
from src.core.types import EvalResult, TrialRecord
from web.app import create_app


class _RepeatingActor(BaseActor):
    def __init__(self, outputs: List[str]):
        self.outputs = outputs
        self.calls = 0

    def act(
        self,
        task: Any,
        memory: List[str],
        prev_trial: Optional[TrialRecord] = None,
    ) -> Tuple[Any, str, int, int, float]:
        out = self.outputs[min(self.calls, len(self.outputs) - 1)]
        self.calls += 1
        return out, out, 20, 10, 1.0


class _ScoredEvaluator(BaseEvaluator):
    def __init__(self, scores: List[float], feedbacks: List[str]):
        self.scores = scores
        self.feedbacks = feedbacks
        self.idx = 0

    def evaluate(self, task: Any, trajectory: Any, output: str) -> EvalResult:
        pos = min(self.idx, len(self.scores) - 1)
        sc = self.scores[pos]
        fb = self.feedbacks[pos]
        self.idx += 1
        return EvalResult(passed=(sc >= 1.0), score=sc, feedback=fb)


class _StructuredReflector(BaseReflector):
    def reflect(
        self,
        task: Any,
        trajectory: Any,
        output: str,
        eval_result: EvalResult,
        memory: List[str],
    ) -> Tuple[str, int, int, float]:
        return (
            "ErrorType: edge_case\n"
            "Cause: Missed empty input handling.\n"
            "Rule: Check empty list before indexing element 0."
        ), 15, 12, 1.0


class TestSmartMemoryAndResourceControl(unittest.TestCase):
    def test_parse_structured_and_fallback(self):
        et, cause, rule = parse_structured_reflection(
            "ErrorType: logic\nCause: Used > instead of >=.\nRule: Use inclusive boundary >=."
        )
        self.assertEqual(et, "logic")
        self.assertIn(">=", cause)
        self.assertIn("inclusive", rule)

        _, _, rule = parse_structured_reflection("ErrorType: logic | Cause: Missing mask | Rule: Use `x | mask`.")
        self.assertEqual(rule, "Use `x | mask`.")

        et2, cause2, rule2 = parse_structured_reflection("First sentence explains bug. Second gives fix. Third extra.")
        self.assertEqual(et2, "general")
        self.assertEqual(cause2, "")
        self.assertIn("First sentence", rule2)
        self.assertNotIn("Third extra", rule2)

    def test_deduplication_and_token_budget(self):
        mem = SmartEpisodicMemory(capacity=5, max_tokens=45, dedup_threshold=0.75)
        added1 = mem.add("ErrorType: edge_case\nCause: Empty list.\nRule: Handle empty list safely.", trial=0, severity=0.9)
        added2 = mem.add("ErrorType: edge_case\nCause: Empty list.\nRule: Handle empty list safely!", trial=1, severity=0.8)
        added3 = mem.add(
            "ErrorType: logic\nCause: Off by one in binary search loop.\nRule: Use left <= right and update mid carefully.",
            trial=2,
            severity=0.7,
        )
        self.assertTrue(added1)
        self.assertFalse(added2)
        self.assertTrue(added3)
        self.assertEqual(mem.num_dedup_skipped, 1)

        items, stats = mem.retrieve(query="binary search off by one loop", current_trial=3)
        self.assertGreaterEqual(len(items), 1)
        self.assertLessEqual(stats["memory_tokens_used"], 45)
        # Most relevant item should rank first
        self.assertIn("binary search", items[0])

    def test_cross_task_bank_persistence_and_retrieval(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bank_file = str(Path(tmpdir) / "bank.jsonl")
            mem1 = SmartEpisodicMemory(capacity=4, max_tokens=200, bank_path=bank_file)
            mem1.add(
                "ErrorType: edge_case\nCause: Division by zero on empty array.\nRule: Return 0 when array length is zero.",
                trial=0,
                severity=1.0,
                task_id="HumanEval/10",
                persist_to_bank=True,
            )

            mem2 = SmartEpisodicMemory(capacity=4, max_tokens=200, bank_path=bank_file)
            retrieved, _ = mem2.retrieve(query="compute average of array length zero division", include_bank=True)
            self.assertEqual(len(retrieved), 1)
            self.assertIn("(Prior Task)", retrieved[0])
            self.assertIn("Division by zero", retrieved[0])

    def test_tight_budget_keeps_whole_rule_or_skips_it(self):
        rule = "Use >= when the score equals zero."
        reflection = f"ErrorType: logic\nCause: An inclusive boundary is necessary.\nRule: {rule}"
        tight = SmartEpisodicMemory(max_tokens=estimate_tokens(rule))
        tight.add(reflection)
        selected, stats = tight.retrieve()
        self.assertEqual(selected, [rule])
        self.assertEqual(stats["memory_tokens_used"], tight.max_tokens)

        tiny = SmartEpisodicMemory(max_tokens=2)
        tiny.add(reflection)
        self.assertEqual(tiny.retrieve()[0], [])

    def test_dedup_preserves_rules_with_different_comparisons(self):
        mem = SmartEpisodicMemory()
        self.assertTrue(mem.add("Rule: Use >= for every score at the threshold."))
        self.assertTrue(mem.add("Rule: Use > for every score at the threshold."))

    def test_runner_stagnation_early_stop(self):
        runner = ReflexionRunner(
            actor=_RepeatingActor(["bad", "bad", "bad", "bad"]),
            evaluator=_ScoredEvaluator(
                scores=[0.2, 0.2, 0.2],
                feedbacks=["AssertionError: f([]) failed", "AssertionError: f([]) failed", "AssertionError: f([]) failed"],
            ),
            reflector=_StructuredReflector(),
            max_trials=5,
            memory_type="smart",
            memory_token_budget=120,
            stop_on_stagnation=True,
        )
        ep = runner.run("stag1", {"prompt": "def f(x): pass"})
        self.assertFalse(ep.passed)
        # Stops on trial 1 (2nd attempt) once identical failure repeats without score gain
        self.assertEqual(ep.num_trials, 2)
        self.assertEqual(ep.metadata["stop_reason"], "stagnation")

    def test_runner_custom_score_threshold(self):
        runner = ReflexionRunner(
            actor=_RepeatingActor(["partial"]),
            evaluator=_ScoredEvaluator(scores=[0.85], feedbacks=["5/6 tests passed"]),
            reflector=_StructuredReflector(),
            max_trials=3,
            memory_type="smart",
            score_threshold=0.8,
        )
        ep = runner.run("tau1", {"prompt": "def f(x): pass"})
        self.assertFalse(ep.passed)
        self.assertFalse(ep.trials[0].eval_result.passed)
        self.assertEqual(ep.num_trials, 1)
        self.assertEqual(ep.metadata["stop_reason"], "score_threshold")

    def test_different_outputs_do_not_stagnate_on_binary_feedback(self):
        runner = ReflexionRunner(
            actor=_RepeatingActor(["guess one", "guess two", "correct"]),
            evaluator=_ScoredEvaluator([0.0, 0.0, 1.0], ["incorrect", "incorrect", "correct"]),
            reflector=_StructuredReflector(),
            max_trials=3,
            stop_on_stagnation=True,
        )
        self.assertTrue(runner.run("qa", "question").passed)

    def test_web_api_smart_memory_offline_run(self):
        app = create_app()
        client = app.test_client()
        resp = client.post(
            "/api/run",
            json={
                "domain": "programming",
                "dataset": "humaneval",
                "task_id": "HumanEval/0",
                "mode": "reflexion",
                "memory_type": "smart",
                "memory_budget": 160,
                "stop_on_stagnation": True,
                "offline_mock": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["memory_type"], "smart")
        self.assertTrue(data["gt_passed"])
        self.assertEqual(data["stop_reason"], "passed")
        self.assertIn("[logic]", data["trials"][1]["memory_used"][0])


if __name__ == "__main__":
    unittest.main()
