"""Download and normalize HumanEval, MBPP (sanitized), and HotPotQA datasets."""

import argparse
import ast
import gzip
import json
import random
from pathlib import Path
from typing import Dict, List, Optional

import requests


HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
MBPP_SANITIZED_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json"
)
HOTPOTQA_HF_API = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=hotpotqa/hotpot_qa&config=distractor&split=validation"
)


def _write_jsonl(path: Path, records: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _extract_mbpp_signature(code: str, prompt: str) -> Optional[Dict[str, str]]:
    """Extract function name and signature line from canonical MBPP solution."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    funcs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if not funcs:
        return None
    # Pick the last top-level function definition as the main entry point (common in MBPP)
    target = funcs[-1]
    lines = code.splitlines()
    sig_line = lines[target.lineno - 1].strip()
    if not sig_line.endswith(":"):
        sig_line = f"def {target.name}({ast.unparse(target.args)}):"

    # Keep any top-level imports that appear in the reference code
    import_lines = [
        lines[n.lineno - 1]
        for n in tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
    ]
    header = "\n".join(import_lines) + ("\n\n" if import_lines else "")
    docstring = prompt.replace('"""', '\\"\\"\\"')
    formatted_prompt = f'{header}{sig_line}\n    """\n    {docstring}\n    """\n'
    return {"entry_point": target.name, "prompt": formatted_prompt}


def prepare_humaneval(out_dir: Path) -> int:
    resp = requests.get(HUMANEVAL_URL, timeout=60)
    resp.raise_for_status()
    raw = gzip.decompress(resp.content).decode("utf-8")
    records = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        records.append(
            {
                "task_id": item["task_id"],
                "prompt": item["prompt"],
                "entry_point": item["entry_point"],
                "canonical_solution": item["canonical_solution"],
                "test": item["test"],
                "benchmark": "humaneval",
            }
        )
    _write_jsonl(out_dir / "humaneval.jsonl", records)
    return len(records)


def prepare_mbpp(out_dir: Path) -> int:
    resp = requests.get(MBPP_SANITIZED_URL, timeout=60)
    resp.raise_for_status()
    items = resp.json()
    records = []
    for item in items:
        sig_info = _extract_mbpp_signature(item["code"], item["prompt"])
        if sig_info is None:
            continue
        tid = int(item["task_id"])
        split = "test" if 11 <= tid <= 510 else "other"
        imports = item.get("test_imports") or []
        tests = item.get("test_list") or []
        test_block = "\n".join(imports + tests)
        records.append(
            {
                "task_id": f"MBPP/{tid}",
                "numeric_id": tid,
                "split": split,
                "prompt": sig_info["prompt"],
                "description": item["prompt"],
                "entry_point": sig_info["entry_point"],
                "canonical_solution": item["code"],
                "test_list": tests,
                "test_imports": imports,
                "test": test_block,
                "benchmark": "mbpp",
            }
        )
    _write_jsonl(out_dir / "mbpp_sanitized.jsonl", records)
    test_records = [r for r in records if r["split"] == "test"]
    _write_jsonl(out_dir / "mbpp_test.jsonl", test_records)
    return len(records)


def prepare_hotpotqa(out_dir: Path, num_samples: int = 100, pool_size: int = 500, seed: int = 42) -> int:
    rows: List[Dict] = []
    batch = 100
    for offset in range(0, pool_size, batch):
        length = min(batch, pool_size - offset)
        url = f"{HOTPOTQA_HF_API}&offset={offset}&length={length}"
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        for entry in data.get("rows", []):
            rows.append(entry["row"])

    rng = random.Random(seed)
    sampled = rng.sample(rows, min(num_samples, len(rows)))

    records = []
    for idx, row in enumerate(sampled):
        titles = row["context"]["title"]
        sent_lists = row["context"]["sentences"]
        paragraphs = [
            {"title": t, "text": " ".join(s.strip() for s in sents)}
            for t, sents in zip(titles, sent_lists)
        ]

        sf_titles = set(row["supporting_facts"]["title"])
        gt_paragraphs = [p for p in paragraphs if p["title"] in sf_titles]
        gt_context = "\n\n".join(f"{p['title']}: {p['text']}" for p in gt_paragraphs)

        records.append(
            {
                "task_id": f"HotPotQA/{idx:03d}",
                "source_id": row["id"],
                "question": row["question"],
                "answer": row["answer"],
                "type": row["type"],
                "level": row["level"],
                "supporting_titles": sorted(sf_titles),
                "gt_context": gt_context,
                "paragraphs": paragraphs,
                "benchmark": "hotpotqa",
            }
        )

    _write_jsonl(out_dir / f"hotpotqa_{len(records)}.jsonl", records)
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and normalize benchmarks for Reflexion.")
    parser.add_argument("--out-dir", type=str, default="data/processed")
    parser.add_argument("--hotpot-n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    n_he = prepare_humaneval(out_dir)
    print(f"Saved HumanEval: {n_he} problems -> {out_dir / 'humaneval.jsonl'}")

    n_mbpp = prepare_mbpp(out_dir)
    print(f"Saved MBPP sanitized: {n_mbpp} problems -> {out_dir / 'mbpp_sanitized.jsonl'}")

    n_hp = prepare_hotpotqa(out_dir, num_samples=args.hotpot_n, seed=args.seed)
    print(f"Saved HotPotQA: {n_hp} questions -> {out_dir / f'hotpotqa_{n_hp}.jsonl'}")


if __name__ == "__main__":
    main()
