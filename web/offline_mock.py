"""Deterministic offline MockLLMClient builders for UI preview without API calls."""

from typing import Dict, List

from src.llm.mock_client import MockLLMClient


def build_offline_programming_mock(problem: Dict, mode: str, memory_type: str = "fifo") -> MockLLMClient:
    """
    Build a deterministic offline mock client for a programming problem.
    Demonstrates an initial failing implementation followed by reflection and recovery
    using the dataset's reference solution (for UI inspection/testing only).
    """
    entry = problem["entry_point"]
    prompt = problem["prompt"]
    canonical = problem.get("canonical_solution", "")
    benchmark = problem.get("benchmark", "humaneval")

    if benchmark == "humaneval" and canonical:
        fixed_code = f"```python\n{prompt}{canonical}\n```"
    elif canonical:
        fixed_code = f"```python\n{canonical}\n```"
    else:
        fixed_code = f"```python\n{prompt}    return None\n```"

    buggy_code = f"```python\n{prompt}    # Initial flawed attempt\n    return None\n```"

    # Extract up to 3 real asserts if MBPP, or synthesize simple smoke tests from docstring/entry_point
    test_lines: List[str] = []
    if problem.get("test_list"):
        test_lines = problem["test_list"][:3]
    else:
        for line in prompt.splitlines():
            s = line.strip()
            if s.startswith(">>>") and entry in s:
                call_expr = s.lstrip("> ").strip()
                test_lines.append(f"assert {call_expr} is not None")
        if not test_lines:
            test_lines = [f"assert callable({entry})"]

    gen_tests_resp = "```python\n" + "\n".join(test_lines[:4]) + "\n```"
    if memory_type in ("smart", "evidence"):
        reflection_resp = (
            "ErrorType: logic\n"
            f"Cause: `{entry}` returned placeholder None instead of implementing the docstring logic.\n"
            f"Rule: Implement full algorithm for `{entry}` covering boundary conditions tested by unit assertions."
        )
    else:
        reflection_resp = (
            f"My initial implementation of `{entry}` returned a placeholder `None` instead of handling "
            "the required specification logic and edge cases. In the next trial, I will implement the complete "
            "algorithm matching the docstring and verify it against the failing assertions."
        )

    if mode == "base":
        return MockLLMClient(responses=[buggy_code], model="offline-mock")
    if mode == "no_test":
        return MockLLMClient(
            responses=[buggy_code, reflection_resp, fixed_code, reflection_resp, fixed_code],
            model="offline-mock",
        )
    if mode == "no_reflection":
        return MockLLMClient(
            responses=[gen_tests_resp, buggy_code, fixed_code],
            model="offline-mock",
        )
    return MockLLMClient(
        responses=[gen_tests_resp, buggy_code, reflection_resp, fixed_code],
        model="offline-mock",
    )


def build_offline_reasoning_mock(item: Dict, strategy: str, memory_type: str = "fifo") -> MockLLMClient:
    """Build a deterministic offline mock client for a HotPotQA question."""
    gold = item.get("answer", "unknown")
    paragraphs = item.get("paragraphs", [])
    titles = item.get("supporting_titles") or [p["title"] for p in paragraphs] or ["Context"]
    first_title, second_title = titles[0], titles[-1]
    second_text = next((p["text"] for p in paragraphs if p["title"] == second_title), "")
    keyword = next((word for word in second_title.split() if word.casefold() in second_text.casefold()), second_title)

    wrong_thought = (
        "Thought: Based on an initial quick reading, I will guess a partial entity.\n"
        "Action: Finish[unknown answer]"
    )
    correct_thought = (
        f"Thought: Cross-checking the supporting facts carefully confirms the exact answer is {gold}.\n"
        f"Action: Finish[{gold}]"
    )
    if memory_type == "smart":
        reflection = (
            "ErrorType: entity_mismatch\n"
            "Cause: Submitted a vague guess without cross-checking both supporting paragraphs.\n"
            "Rule: Verify the bridge entity across supporting facts and emit only the concise exact entity in Finish[]."
        )
    else:
        reflection = (
            "My previous answer was too vague and did not strictly verify both supporting entities in the question. "
            "In the next trial, I will align the exact entity mentioned in the supporting evidence before calling Finish."
        )

    if strategy.startswith("react"):
        if "reflexion" not in strategy:
            return MockLLMClient(
                responses=[
                    f"Thought 1: Search the first relevant topic.\nAction 1: Search[{first_title}]",
                    "Thought 2: I am unsure, submitting an initial guess.\nAction 2: Finish[unknown answer]",
                ],
                model="offline-mock",
            )
        return MockLLMClient(
            responses=[
                f"Thought 1: Search the first topic.\nAction 1: Search[{first_title}]",
                "Thought 2: Submit initial guess.\nAction 2: Finish[unknown answer]",
                reflection,
                f"Action 1: Search[{first_title}]",
                f"Action 2: Search[{second_title}]",
                f"Action 3: Lookup[{keyword}]",
                f"Action 4: Finish[{gold}]",
            ],
            model="offline-mock",
        )

    if strategy.endswith("_only"):
        return MockLLMClient(responses=[wrong_thought], model="offline-mock")
    if strategy == "cot_gt_epm":
        return MockLLMClient(responses=[wrong_thought, correct_thought], model="offline-mock")
    return MockLLMClient(responses=[wrong_thought, reflection, correct_thought], model="offline-mock")
