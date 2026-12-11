"""Structured, deduplicated, token-budgeted episodic memory (Section 5 extension)."""

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


_TOKEN_RE = re.compile(r"\w+")
_TOKEN_PIECE_RE = re.compile(r"\w+|[^\w\s]")
_RULE_CONDITION_RE = re.compile(r"==|!=|<=|>=|<|>|\b(?:not|never|unless|except)\b", re.IGNORECASE)
_FIELD_RE = re.compile(r"(?:^|\n|\|)[ \t]*(ErrorType|Cause|Rule)[ \t]*:[ \t]*", re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    """Estimate token cost for text and code without assuming a model tokenizer."""
    return sum(math.ceil(len(piece.encode("utf-8")) / 4) for piece in _TOKEN_PIECE_RE.findall(text))


def _tokenize_norm(text: str) -> List[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _cosine_similarity(text_a: str, text_b: str) -> float:
    ta = _tokenize_norm(text_a)
    tb = _tokenize_norm(text_b)
    if not ta or not tb:
        return 0.0
    ca = Counter(ta)
    cb = Counter(tb)
    common = set(ca.keys()) & set(cb.keys())
    if not common:
        return 0.0
    dot = sum(ca[k] * cb[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in ca.values()))
    norm_b = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (norm_a * norm_b) if (norm_a > 0 and norm_b > 0) else 0.0


def parse_structured_reflection(raw_text: str) -> Tuple[str, str, str]:
    """
    Parse optional `ErrorType: ... | Cause: ... | Rule: ...` lines into compact fields.
    Falls back cleanly to raw text when an LLM responds in free-form prose.
    """
    text = raw_text.strip()
    fields = _FIELD_RE.split(text)
    values = {name.lower(): value.strip() for name, value in zip(fields[1::2], fields[2::2])}
    err_type = values.get("errortype", "").lower() or "general"
    cause = values.get("cause", "")
    rule = values.get("rule", "")

    if not rule:
        # Compact fallback: keep at most 2 concise sentences from free-form text
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        rule = " ".join(sentences[:2]) if sentences else text
    return err_type, cause, rule


@dataclass
class MemoryEntry:
    raw_text: str
    error_type: str
    cause: str
    rule: str
    trial: int
    severity: float = 1.0
    task_id: str = ""
    token_count: int = 0
    target_test: str = ""
    supported: bool = False

    def compact_text(self, include_cause: bool = True) -> str:
        if include_cause and self.cause:
            return f"[{self.error_type}] {self.rule} (Cause: {self.cause})"
        return f"[{self.error_type}] {self.rule}"

    def to_dict(self) -> Dict:
        return asdict(self)


class SmartEpisodicMemory:
    """
    Extends Reflexion's FIFO sliding window (Shinn et al., 2023, Sec. 5 Limitations) with:
      1. Structured reflection compression (`[error_type] rule (cause)`).
      2. Near-duplicate suppression via cosine similarity.
      3. Relevance + severity + recency priority ranking.
      4. Hard token-budget packing (`max_tokens`) to optimize context usage.
      5. Optional persistent JSONL bank for cross-task experience retrieval.
    """

    def __init__(
        self,
        capacity: int = 6,
        max_tokens: int = 180,
        dedup_threshold: float = 0.78,
        w_relevance: float = 0.45,
        w_severity: float = 0.30,
        w_recency: float = 0.25,
        bank_path: Optional[str] = None,
    ):
        self.capacity = max(0, capacity)
        self.max_tokens = max(0, max_tokens)
        self.dedup_threshold = dedup_threshold
        self.w_relevance = w_relevance
        self.w_severity = w_severity
        self.w_recency = w_recency
        self.bank_path = Path(bank_path) if bank_path else None

        self._entries: List[MemoryEntry] = []
        self._bank_entries: List[MemoryEntry] = []
        self.num_dedup_skipped = 0
        self._selected: List[MemoryEntry] = []

        if self.bank_path and self.bank_path.exists():
            self._load_bank()

    def _load_bank(self) -> None:
        assert self.bank_path is not None
        with self.bank_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                self._bank_entries.append(MemoryEntry(**d))

    def _append_bank(self, entry: MemoryEntry) -> None:
        if self.bank_path is None:
            return
        self.bank_path.parent.mkdir(parents=True, exist_ok=True)
        with self.bank_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        self._bank_entries.append(entry)

    def add(
        self,
        reflection: str,
        trial: int = 0,
        severity: float = 1.0,
        task_id: str = "",
        persist_to_bank: bool = False,
        target_test: str = "",
    ) -> bool:
        text = reflection.strip()
        if not text or self.capacity == 0 or self.max_tokens == 0:
            return False

        err_type, cause, rule = parse_structured_reflection(text)
        compact = f"[{err_type}] {rule}" + (f" (Cause: {cause})" if cause else "")

        # Keep similar rules when a changed comparison or negation can reverse the fix.
        conditions = _RULE_CONDITION_RE.findall(rule.casefold())
        for existing in self._entries:
            if (
                existing.target_test == target_test
                and conditions == _RULE_CONDITION_RE.findall(existing.rule.casefold())
                and _cosine_similarity(compact, existing.compact_text()) >= self.dedup_threshold
            ):
                self.num_dedup_skipped += 1
                # Refresh recency/severity if repeated
                existing.trial = max(existing.trial, trial)
                existing.severity = max(existing.severity, severity)
                return False

        entry = MemoryEntry(
            raw_text=text,
            error_type=err_type,
            cause=cause,
            rule=rule,
            trial=trial,
            severity=max(0.0, min(1.0, float(severity))),
            task_id=task_id,
            token_count=estimate_tokens(compact),
            target_test=target_test,
        )
        self._entries.append(entry)
        if len(self._entries) > self.capacity:
            # Drop lowest-severity oldest entry instead of blind FIFO
            self._entries.sort(key=lambda e: (e.supported, e.severity, e.trial))
            self._entries.pop(0)

        if persist_to_bank:
            self._append_bank(entry)
        return True

    def observe_repair(self, before: List[Dict], after: List[Dict]) -> List[Dict]:
        """Attribute transitions only to notes actually supplied to the repair prompt."""
        previous = {row["test"]: row["passed"] for row in before}
        current = {row["test"]: row["passed"] for row in after}
        if not previous or previous.keys() != current.keys():
            return []
        regressions = [test for test in previous if previous[test] and not current[test]]
        observations = []
        for entry in self._selected:
            target = entry.target_test
            if target not in previous:
                continue
            if not current[target]:
                entry.supported = False
            elif not previous[target] and not regressions:
                entry.supported = True
            observations.append({
                "rule": entry.rule, "target_test": target, "before": previous[target],
                "after": current[target], "regressions": regressions, "supported": entry.supported,
            })
        return observations

    def retrieve(
        self,
        query: str = "",
        current_trial: int = 0,
        include_bank: bool = False,
        max_bank_items: int = 2,
    ) -> Tuple[List[str], Dict[str, int]]:
        """Rank candidate entries by Priority(e, q) and pack strictly within `max_tokens`."""
        candidates: List[Tuple[float, MemoryEntry, bool]] = []
        max_t = max(1, current_trial)

        for entry in self._entries:
            rel = _cosine_similarity(entry.compact_text(), query) if query else 0.5
            rec = min(1.0, (entry.trial + 1) / (max_t + 1))
            prio = self.w_relevance * rel + self.w_severity * entry.severity + self.w_recency * rec
            candidates.append((prio, entry, False))

        if include_bank and self._bank_entries and query:
            bank_scored = []
            for b_entry in self._bank_entries:
                rel = _cosine_similarity(b_entry.compact_text(), query)
                if rel >= 0.2:
                    bank_scored.append((rel * 0.75, b_entry, True))
            bank_scored.sort(key=lambda x: x[0], reverse=True)
            candidates.extend(bank_scored[:max_bank_items])

        candidates.sort(key=lambda x: (x[1].supported, x[0]), reverse=True)

        selected: List[str] = []
        self._selected = []
        used_tokens = 0
        raw_tokens_all = sum(estimate_tokens(e.raw_text) for e in self._entries)

        for _, entry, is_bank in candidates:
            prefix = "(Prior Task) " if is_bank else ""
            # Preserve the complete instruction. Drop the explanation first if space is tight.
            for candidate in (entry.compact_text(), entry.compact_text(include_cause=False), entry.rule):
                formatted = prefix + candidate
                toks = estimate_tokens(formatted)
                if used_tokens + toks <= self.max_tokens:
                    selected.append(formatted)
                    if not is_bank:
                        self._selected.append(entry)
                    used_tokens += toks
                    break

        stats = {
            "entries_total": len(self._entries),
            "entries_selected": len(selected),
            "memory_tokens_used": used_tokens,
            "raw_memory_tokens": raw_tokens_all,
            "dedup_skipped": self.num_dedup_skipped,
        }
        return selected, stats

    def get_all(self) -> List[str]:
        return [e.compact_text() for e in self._entries]

    def __len__(self) -> int:
        return len(self._entries)
