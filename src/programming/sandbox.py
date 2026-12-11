import ast
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple


_FORBIDDEN_MODULES = {
    "subprocess",
    "socket",
    "shutil",
    "ctypes",
    "multiprocessing",
    "urllib",
    "http",
    "requests",
}
_FORBIDDEN_CALLS = {"system", "popen", "remove", "unlink", "rmdir", "rmtree", "eval", "exec", "open"}


def check_code_safety(code: str) -> Tuple[bool, str]:
    """Basic static AST guard before running LLM-generated code in a subprocess."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_MODULES:
                    return False, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in _FORBIDDEN_MODULES:
                return False, f"Disallowed import: {node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return False, f"Disallowed call: {node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("system", "popen", "rmtree"):
                return False, f"Disallowed call: {node.func.attr}"
    return True, ""


def _strip_code_fences(raw_text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return "\n\n".join(b.rstrip() for b in blocks)
    return raw_text.strip()


def extract_python_code(
    raw_text: str, prompt: str, entry_point: str, *, previous_code: Optional[str] = None
) -> str:
    """Assemble executable Python code from either a full function or a body-only completion."""
    cleaned = _strip_code_fences(raw_text)
    if not cleaned.strip():
        if previous_code is not None:
            return previous_code
        return prompt + "    pass\n"

    # Case 1: Model returned a full function definition matching entry_point
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", cleaned, flags=re.MULTILINE):
        # Preserve top-level imports/helpers from prompt if missing in cleaned output
        prompt_imports = []
        for line in prompt.splitlines():
            s = line.strip()
            if (s.startswith("import ") or s.startswith("from ")) and s not in cleaned:
                prompt_imports.append(line)
        prefix = ("\n".join(prompt_imports) + "\n\n") if prompt_imports else ""
        return prefix + cleaned + "\n"

    # Case 2: Model returned function body only -> ensure 4-space indentation under prompt
    lines = cleaned.splitlines()
    first_nonempty = next((l for l in lines if l.strip()), "")
    if first_nonempty and not first_nonempty.startswith((" ", "\t")):
        body = "\n".join(("    " + l if l.strip() else "") for l in lines)
    else:
        body = cleaned
    sep = "" if prompt.endswith("\n") else "\n"
    return f"{prompt}{sep}{body}\n"


def filter_valid_tests(raw_text: str, entry_point: str, max_tests: int = 6) -> List[str]:
    """Extract syntactically valid assert statements referencing entry_point using AST."""
    cleaned = _strip_code_fences(raw_text)
    seen = set()
    valid: List[str] = []

    for line in cleaned.splitlines():
        stmt = line.strip()
        # Strip optional bullet numbering like "1. assert ..." or "- assert ..."
        stmt = re.sub(r"^(?:[-*]|\d+[.)])\s*", "", stmt)
        if not stmt.startswith("assert "):
            continue
        if entry_point not in stmt:
            continue
        if stmt in seen:
            continue
        try:
            tree = ast.parse(stmt)
        except SyntaxError:
            continue
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
            continue
        safe, _ = check_code_safety(stmt)
        if not safe:
            continue
        seen.add(stmt)
        valid.append(stmt)
        if len(valid) >= max_tests:
            break

    return valid


def _exec_script_isolated(script_text: str, timeout: float = 3.0) -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="reflexion_sbx_") as tmpdir:
        script_path = Path(tmpdir) / "run_check.py"
        script_path.write_text(script_text, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.returncode == 0:
                return True, ""
            err = (proc.stderr or proc.stdout or f"Exited with code {proc.returncode}").strip()
            # Keep tail of traceback so prompt feedback stays concise
            err_lines = err.splitlines()
            short_err = "\n".join(err_lines[-6:])
            return False, short_err
        except subprocess.TimeoutExpired:
            return False, f"TimeoutError: execution exceeded {timeout}s"


def run_internal_tests(
    code: str,
    tests: List[str],
    timeout: float = 3.0,
) -> Tuple[bool, str, List[Dict]]:
    """Run each self-generated unit test in isolation and build structured textual feedback."""
    safe, reason = check_code_safety(code)
    if not safe:
        return False, f"Code safety/syntax check failed: {reason}", []

    if not tests:
        return False, "No valid internal unit tests available.", []

    passed_list: List[str] = []
    failed_list: List[str] = []
    per_test: List[Dict] = []

    for test_stmt in tests:
        script = f"{code}\n\n{test_stmt}\n"
        ok, err = _exec_script_isolated(script, timeout=timeout)
        per_test.append({"test": test_stmt, "passed": ok, "error": err})
        if ok:
            passed_list.append(test_stmt)
        else:
            err_oneline = err.splitlines()[-1] if err else "AssertionError"
            failed_list.append(f"{test_stmt}  # {err_oneline}")

    all_passed = len(failed_list) == 0 and len(passed_list) > 0
    lines = []
    if passed_list:
        lines.append("Tests passed:")
        lines.extend(passed_list)
    if failed_list:
        lines.append("Tests failed:")
        lines.extend(failed_list)
    feedback = "\n".join(lines)
    return all_passed, feedback, per_test


def run_ground_truth(code: str, problem: Dict, timeout: float = 5.0) -> Tuple[bool, str]:
    """Evaluate final submission once against official hidden benchmark tests."""
    safe, reason = check_code_safety(code)
    if not safe:
        return False, f"Safety/syntax check failed: {reason}"

    benchmark = problem.get("benchmark", "humaneval")
    if benchmark == "humaneval":
        script = f"{code}\n\n{problem['test']}\n\ncheck({problem['entry_point']})\n"
    else:
        script = f"{code}\n\n{problem['test']}\n"
    return _exec_script_isolated(script, timeout=timeout)


def compute_test_confusion_matrix(records: List[Dict]) -> Dict[str, float]:
    """
    Compute Pass@1 and Table 2 (Shinn et al., 2023) internal test suite reliability rates:
      TP_rate = P(solution pass | tests pass)
      FP_rate = P(solution fail | tests pass)
      FN_rate = P(solution pass | tests fail)
      TN_rate = P(solution fail | tests fail)
    """
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "pass_at_1": 0.0,
            "internal_evaluated": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "tp_rate": 0.0,
            "fp_rate": 0.0,
            "fn_rate": 0.0,
            "tn_rate": 0.0,
        }

    tp = fp = fn = tn = 0
    gt_passed = 0
    for rec in records:
        gt_pass = bool(rec.get("gt_passed", False))
        if gt_pass:
            gt_passed += 1
        int_pass = rec.get("internal_passed")
        if int_pass is None or rec.get("num_generated_tests") == 0:
            continue
        if int_pass and gt_pass:
            tp += 1
        elif int_pass and not gt_pass:
            fp += 1
        elif not int_pass and gt_pass:
            fn += 1
        else:
            tn += 1

    pos_int = tp + fp
    neg_int = fn + tn
    return {
        "n": n,
        "pass_at_1": gt_passed / n,
        "internal_evaluated": pos_int + neg_int,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "tp_rate": tp / pos_int if pos_int else 0.0,
        "fp_rate": fp / pos_int if pos_int else 0.0,
        "fn_rate": fn / neg_int if neg_int else 0.0,
        "tn_rate": tn / neg_int if neg_int else 0.0,
    }
