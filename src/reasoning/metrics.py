import re
import string
from collections import Counter
from typing import Dict, List


def normalize_answer(text: str) -> str:
    """Official HotPotQA/SQuAD answer normalization: lowercase, strip punctuation, articles, extra spaces."""
    s = text.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = " ".join(s.split())
    return s


def exact_match(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_norm = normalize_answer(prediction)
    gold_norm = normalize_answer(ground_truth)
    if pred_norm in ("yes", "no", "noanswer") or gold_norm in ("yes", "no", "noanswer"):
        return 1.0 if pred_norm == gold_norm else 0.0

    pred_tokens = pred_norm.split()
    gold_tokens = gold_norm.split()
    if not pred_tokens or not gold_tokens:
        return 1.0 if pred_tokens == gold_tokens else 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def compute_cumulative_success(records: List[Dict], max_trials: int) -> List[float]:
    """Compute cumulative Success@t (proportion of tasks solved by trial t) for t = 0..max_trials-1."""
    if not records or max_trials <= 0:
        return []
    n = len(records)
    curve = []
    for t in range(max_trials):
        solved = 0
        for rec in records:
            trials = rec.get("trials", [])
            if any(tr.get("eval_result", {}).get("passed", False) for tr in trials[: t + 1]):
                solved += 1
        curve.append(solved / n)
    return curve
