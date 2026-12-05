import json
import unittest
from pathlib import Path

from src.llm.mock_client import MockLLMClient
from src.reasoning.agent import ReasoningExperimentRunner
from src.reasoning.metrics import compute_cumulative_success, exact_match, normalize_answer, token_f1
from src.reasoning.wiki_env import ReActWikiEnv, parse_react_action


SAMPLE_HOTPOT = {
    "task_id": "HotPotQA/test",
    "question": "What profession do John Lanchester and Alan Dean Foster have in common?",
    "answer": "novelist",
    "gt_context": (
        "John Lanchester: John Lanchester is a British journalist and novelist.\n\n"
        "Alan Dean Foster: Alan Dean Foster is an American novelist and screenwriter."
    ),
    "paragraphs": [
        {"title": "John Lanchester", "text": "John Lanchester is a British journalist and novelist. He wrote Capital."},
        {"title": "Alan Dean Foster", "text": "Alan Dean Foster is an American novelist and screenwriter."},
        {"title": "Unrelated Page", "text": "This paragraph is a distractor."},
    ],
}


class TestReasoningAgents(unittest.TestCase):
    def test_metrics_normalization_em_and_f1(self):
        self.assertEqual(normalize_answer("The New York, Campaign!"), "new york campaign")
        self.assertTrue(exact_match("The Novelist.", "novelist"))
        self.assertFalse(exact_match("yes", "no"))
        self.assertEqual(token_f1("yes", "no"), 0.0)
        self.assertAlmostEqual(token_f1("novelist and screenwriter", "novelist"), 0.5)

    def test_react_env_search_lookup_finish_and_similar(self):
        env = ReActWikiEnv(SAMPLE_HOTPOT["paragraphs"], mode="local")
        obs1, done1, _ = env.step(*parse_react_action("Thought 1: x\nAction 1: Search[John Lanchester]"))
        self.assertFalse(done1)
        self.assertIn("journalist and novelist", obs1)

        obs2, done2, _ = env.step(*parse_react_action("Action 2: Lookup[Capital]"))
        self.assertFalse(done2)
        self.assertIn("Capital", obs2)

        obs3, done3, _ = env.step(*parse_react_action("Action 3: Search[Missing Entity]"))
        self.assertFalse(done3)
        self.assertIn("Could not find", obs3)
        self.assertIn("Similar:", obs3)

        _, done4, ans = env.step(*parse_react_action("Action 4: Finish[novelist]"))
        self.assertTrue(done4)
        self.assertEqual(ans, "novelist")

    def test_cot_gt_reflexion_recovers_on_second_trial(self):
        llm = MockLLMClient(
            responses=[
                "Thought: Both write books and scripts.\nAction: Finish[novelist and screenwriter]",
                "I included screenwriter which only applies to Alan Dean Foster. Return only novelist.",
                "Thought: Both are novelists.\nAction: Finish[novelist]",
            ]
        )
        runner = ReasoningExperimentRunner(llm=llm, strategy="cot_gt_reflexion", max_trials=4, memory_capacity=3)
        res = runner.solve(SAMPLE_HOTPOT)
        self.assertTrue(res["passed"])
        self.assertEqual(res["num_trials"], 2)
        self.assertEqual(res["final_answer"], "novelist")
        # Verify reflection entered prompt for trial 2
        self.assertIn("only applies to Alan Dean Foster", llm.calls[2][1]["content"])

    def test_cot_gt_epm_without_reflection(self):
        llm = MockLLMClient(
            responses=[
                "Thought: wrong guess.\nAction: Finish[journalist]",
                "Thought: checking again.\nAction: Finish[novelist]",
            ]
        )
        runner = ReasoningExperimentRunner(llm=llm, strategy="cot_gt_epm", max_trials=3)
        res = runner.solve(SAMPLE_HOTPOT)
        self.assertTrue(res["passed"])
        self.assertEqual(res["num_trials"], 2)
        self.assertIsNone(res["trials"][0]["reflection"])
        self.assertIn("Previous Attempt (failed):", llm.calls[1][1]["content"])

    def test_react_reflexion_on_real_dataset_item(self):
        hp_path = Path("data/processed/hotpotqa_100.jsonl")
        if hp_path.exists():
            with hp_path.open(encoding="utf-8") as f:
                item = json.loads(f.readline())
        else:
            item = SAMPLE_HOTPOT
        title0 = item["paragraphs"][0]["title"]
        gold = item["answer"]

        llm = MockLLMClient(
            responses=[
                f"Thought 1: Search first entity.\nAction 1: Search[{title0}]",
                "Thought 2: Guess wrong.\nAction 2: Finish[wrong answer]",
                "I guessed prematurely without verifying the target entity.",
                f"Thought 1: Search carefully.\nAction 1: Search[{title0}]",
                f"Thought 2: Found it.\nAction 2: Finish[{gold}]",
            ]
        )
        runner = ReasoningExperimentRunner(llm=llm, strategy="react_reflexion", max_trials=3, max_react_steps=4)
        res = runner.solve(item)
        self.assertTrue(res["passed"])
        self.assertEqual(res["num_trials"], 2)

        curve = compute_cumulative_success([res], max_trials=3)
        self.assertEqual(curve, [0.0, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
