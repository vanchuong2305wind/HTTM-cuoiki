import tempfile
import unittest
from pathlib import Path
from typing import Any, List, Optional, Tuple

from src.core.memory import EpisodicMemory
from src.core.reflexion import BaseActor, BaseEvaluator, BaseReflector, ReflexionRunner
from src.core.types import EvalResult, TrialRecord
from src.llm.client import OpenAICompatClient


class _DummyActor(BaseActor):
    def __init__(self, outputs: List[str]):
        self.outputs = outputs
        self.seen_memories: List[List[str]] = []

    def act(
        self,
        task: Any,
        memory: List[str],
        prev_trial: Optional[TrialRecord] = None,
    ) -> Tuple[Any, str, int, int, float]:
        self.seen_memories.append(list(memory))
        idx = min(len(self.seen_memories) - 1, len(self.outputs) - 1)
        out = self.outputs[idx]
        return [f"step:{out}"], out, 10, 5, 2.0


class _DummyEvaluator(BaseEvaluator):
    def evaluate(self, task: Any, trajectory: Any, output: str) -> EvalResult:
        ok = output == task["target"]
        return EvalResult(passed=ok, score=1.0 if ok else 0.0, feedback="ok" if ok else "wrong")


class _DummyReflector(BaseReflector):
    def __init__(self):
        self.count = 0

    def reflect(
        self,
        task: Any,
        trajectory: Any,
        output: str,
        eval_result: EvalResult,
        memory: List[str],
    ) -> Tuple[str, int, int, float]:
        self.count += 1
        return f"avoid_{output}", 8, 4, 1.5


class _StubHTTPResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.headers = {}
        self.text = str(payload)

    def json(self):
        return self._payload


class TestCoreReflexion(unittest.TestCase):
    def test_episodic_memory_sliding_window(self):
        mem = EpisodicMemory(capacity=2)
        mem.add("r1")
        mem.add("r2")
        mem.add("r3")
        self.assertEqual(mem.get_all(), ["r2", "r3"])
        self.assertIn("Reflection 1: r2", mem.format_for_prompt())
        self.assertIn("Reflection 2: r3", mem.format_for_prompt())

    def test_memory_zero_capacity(self):
        mem = EpisodicMemory(capacity=0)
        mem.add("ignored")
        self.assertEqual(len(mem), 0)
        self.assertEqual(mem.format_for_prompt(), "")

    def test_runner_stops_on_pass_and_passes_reflections(self):
        actor = _DummyActor(["bad1", "bad2", "good"])
        evaluator = _DummyEvaluator()
        reflector = _DummyReflector()
        runner = ReflexionRunner(
            actor=actor,
            evaluator=evaluator,
            reflector=reflector,
            max_trials=5,
            memory_capacity=2,
            use_self_reflection=True,
        )

        res = runner.run("t1", {"target": "good"})
        self.assertTrue(res.passed)
        self.assertEqual(res.num_trials, 3)
        self.assertEqual(res.final_output, "good")
        self.assertEqual(actor.seen_memories, [[], ["avoid_bad1"], ["avoid_bad1", "avoid_bad2"]])
        self.assertEqual(reflector.count, 2)
        # 3 trials * 10 actor prompt + 2 reflections * 8 prompt
        self.assertEqual(res.total_prompt_tokens, 46)
        self.assertEqual(res.total_completion_tokens, 23)

    def test_runner_consecutive_failures_stop(self):
        actor = _DummyActor(["w1", "w2", "w3", "w4"])
        runner = ReflexionRunner(
            actor=actor,
            evaluator=_DummyEvaluator(),
            reflector=_DummyReflector(),
            max_trials=6,
            memory_capacity=2,
            max_consecutive_failures=3,
        )
        res = runner.run("t2", {"target": "never"})
        self.assertFalse(res.passed)
        self.assertEqual(res.num_trials, 3)
        self.assertIsNone(res.trials[-1].reflection)

    def test_runner_without_self_reflection(self):
        actor = _DummyActor(["w1", "w2"])
        reflector = _DummyReflector()
        runner = ReflexionRunner(
            actor=actor,
            evaluator=_DummyEvaluator(),
            reflector=reflector,
            max_trials=2,
            use_self_reflection=False,
        )
        res = runner.run("t3", {"target": "never"})
        self.assertFalse(res.passed)
        self.assertEqual(reflector.count, 0)
        self.assertEqual(actor.seen_memories, [[], []])

    def test_llm_client_switches_to_fallback_after_key_limit(self):
        client = OpenAICompatClient(model="test-model", api_key="primary", cache_path=None,
                                    fallback_api_keys=["backup"])
        auth_headers = []

        def fake_post(url, headers, payload):
            auth_headers.append(headers["Authorization"])
            if headers["Authorization"] == "Bearer primary":
                return _StubHTTPResponse(429, {})
            return _StubHTTPResponse(200, {"choices": [{"message": {"content": "hello"}}]})

        client._post = fake_post
        self.assertEqual(client.chat([]).content, "hello")
        self.assertEqual(client.chat([]).content, "hello")
        self.assertEqual(auth_headers, ["Bearer primary", "Bearer backup", "Bearer backup"])

    def test_llm_client_disk_cache_and_token_accounting(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = str(Path(tmpdir) / "cache.sqlite")
            client = OpenAICompatClient(model="test-model", api_key="dummy", cache_path=cache_file)
            http_calls = []

            def fake_post(url, headers, payload):
                http_calls.append(payload)
                return _StubHTTPResponse(
                    200,
                    {
                        "choices": [{"message": {"content": "hello"}}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                    },
                )

            client._post = fake_post
            msgs = [{"role": "user", "content": "hi"}]

            r1 = client.chat(msgs, temperature=0.0, max_tokens=32)
            r2 = client.chat(msgs, temperature=0.0, max_tokens=32)

            self.assertEqual(len(http_calls), 1)
            self.assertFalse(r1.cached)
            self.assertTrue(r2.cached)
            self.assertEqual(r1.content, "hello")
            self.assertEqual(r2.content, "hello")
            self.assertEqual(client.num_calls, 1)
            self.assertEqual(client.num_cache_hits, 1)
            self.assertEqual(client.total_prompt_tokens, 24)


if __name__ == "__main__":
    unittest.main()
