"""HumanEval+ v0.1.10 base and plus cases, scored in the local subprocess."""

import copy
import gzip
import hashlib
import json
import marshal
import tempfile
from functools import lru_cache
from pathlib import Path

from .sandbox import run_ground_truth


DATA_REVISION = "v0.1.10"
DATA_FILE = Path(__file__).resolve().parents[2] / "data/processed/humanevalplus_v0.1.10.jsonl.gz"
RELEASE_SHA256 = "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101"


@lru_cache(maxsize=1)
def load_plus_tests():
    content = DATA_FILE.read_bytes()
    if hashlib.sha256(content).hexdigest() != RELEASE_SHA256:
        raise ValueError("HumanEval+ dataset checksum mismatch")
    rows = [json.loads(line) for line in gzip.decompress(content).splitlines()]
    tests = {row["task_id"]: row for row in rows}
    if len(rows) != 164 or set(tests) != {f"HumanEval/{i}" for i in range(164)}:
        raise ValueError("Incomplete or duplicate HumanEval+ test records")
    return tests


@lru_cache(maxsize=164)
def _expected_cases(task_id: str):
    """Compute reference outputs once per task, outside candidate execution time."""
    task = load_plus_tests()[task_id]
    namespace = {}
    exec(task["prompt"] + task["canonical_solution"], namespace)
    reference = namespace[task["entry_point"]]
    inputs = task["base_input"] + task["plus_input"]
    directory = tempfile.TemporaryDirectory(prefix="reflexion_oracle_")
    with (Path(directory.name) / "cases.bin").open("wb") as stream:
        for args in inputs:
            # Preserve tuples and large integers, including on Windows.
            marshal.dump((args, reference(*copy.deepcopy(args))), stream)
    return directory, len(inputs)


def grade_plus(code: str, task_id: str, entry_point: str):
    tests = load_plus_tests()[task_id]
    if tests["entry_point"] != entry_point:
        raise ValueError(f"HumanEval+ entry point mismatch for {task_id}")
    # Match EvalPlus equality, float tolerances and the special find_zero oracle.
    directory, count = _expected_cases(task_id)
    case_file = str(Path(directory.name) / "cases.bin")
    check = f"""
def check(candidate):
    import math
    import marshal
    import numpy as np
    def compare(args, expected):
        out = candidate(*args)
        atol = {tests['atol']!r}
        if {entry_point == 'find_zero'}:
            assert abs(sum(c * math.pow(out, i) for i, c in enumerate(args[0]))) <= atol
            return
        if out == expected:
            return
        floats = isinstance(expected, float) or (
            isinstance(expected, (tuple, list)) and all(isinstance(x, float) for x in expected)
        )
        if not atol and floats:
            atol = 1e-6
        assert atol and type(out) is type(expected)
        if isinstance(expected, (list, tuple)):
            assert len(out) == len(expected)
        assert np.allclose(out, expected, atol=atol, rtol=1e-7)
    with open({case_file!r}, "rb") as stream:
        for _ in range({count}):
            args, expected = marshal.load(stream)
            compare(args, expected)
"""
    return run_ground_truth(code, {"test": check, "entry_point": entry_point}, timeout=15.0)
