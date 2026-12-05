from typing import Dict, List


TEST_GEN_SYSTEM = (
    "You are an expert Python engineer writing thorough unit tests. "
    "Given a function signature and docstring, think briefly about normal cases and edge cases, "
    "then output standalone Python assert statements testing the function."
)


def build_test_gen_messages(prompt: str, entry_point: str, max_tests: int = 6) -> List[Dict[str, str]]:
    user = (
        f"Write up to {max_tests} diverse, standalone Python unit tests for `{entry_point}`.\n"
        "Cover typical inputs, boundary values, and edge cases. "
        "Each test must be a single self-contained line starting with `assert`.\n\n"
        f"Function specification:\n```python\n{prompt}\n```"
    )
    return [
        {"role": "system", "content": TEST_GEN_SYSTEM},
        {"role": "user", "content": user},
    ]


CODE_ACTOR_SYSTEM = (
    "You are a Python programming assistant. Write clean, correct Python implementations "
    "that strictly satisfy the function specification. Return only Python code inside a ```python``` block."
)


def build_code_init_messages(prompt: str) -> List[Dict[str, str]]:
    user = (
        "Complete the following Python function accurately:\n\n"
        f"```python\n{prompt}\n```"
    )
    return [
        {"role": "system", "content": CODE_ACTOR_SYSTEM},
        {"role": "user", "content": user},
    ]


def build_code_refine_messages(
    prompt: str,
    prev_code: str,
    test_feedback: str,
    reflections: List[str],
    use_test_generation: bool = True,
    use_self_reflection: bool = True,
) -> List[Dict[str, str]]:
    parts = [
        "Improve the Python implementation below so it satisfies the specification.",
        f"Specification:\n```python\n{prompt}\n```",
        f"Previous implementation:\n```python\n{prev_code}\n```",
    ]
    if use_test_generation and test_feedback:
        parts.append(f"Unit test results:\n{test_feedback}")
    if use_self_reflection and reflections:
        ref_lines = "\n".join(f"- {r}" for r in reflections)
        parts.append(f"Self-reflection from previous attempt:\n{ref_lines}")
    parts.append("Respond with the corrected full Python function inside a ```python``` block.")
    return [
        {"role": "system", "content": CODE_ACTOR_SYSTEM},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


CODE_REFLECT_SYSTEM = (
    "You are a Python debugging assistant. You will be given a function specification, "
    "an attempted implementation, and optional unit test results. "
    "Write a concise self-reflection (2-4 sentences) diagnosing why the implementation may be incorrect "
    "and giving a concrete plan to fix it. Do not write code."
)


def build_code_reflection_messages(
    prompt: str,
    prev_code: str,
    test_feedback: str,
    memory: List[str],
    use_test_generation: bool = True,
    structured: bool = False,
) -> List[Dict[str, str]]:
    parts = [
        f"Function specification:\n```python\n{prompt}\n```",
        f"Previous implementation:\n```python\n{prev_code}\n```",
    ]
    if use_test_generation and test_feedback:
        parts.append(f"Unit test results:\n{test_feedback}")
    else:
        parts.append(
            "No unit test output is available. Carefully inspect the implementation against the specification "
            "for potential bugs or missed edge cases."
        )
    if memory:
        parts.append("Previous reflections:\n" + "\n".join(f"- {m}" for m in memory))

    if structured:
        parts.append(
            "Respond strictly in 3 concise lines (no code):\n"
            "ErrorType: <logic | edge_case | syntax | type_error | test_mismatch>\n"
            "Cause: <one concise sentence diagnosing the failure>\n"
            "Rule: <one concrete fix rule to follow in the next implementation>"
        )
    else:
        parts.append("Provide a short, actionable self-reflection:")
    return [
        {"role": "system", "content": CODE_REFLECT_SYSTEM},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
