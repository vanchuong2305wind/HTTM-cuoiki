import re
from difflib import get_close_matches
from typing import Dict, List, Optional, Tuple

import requests


def parse_react_action(text: str) -> Tuple[str, str]:
    """Extract (action_type, argument) from a ReAct response line like `Search[Grown-Ups]`."""
    match = re.search(r"\b(Search|Lookup|Finish)\s*\[([^\]]*)\]", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).capitalize(), match.group(2).strip()
    # Fallback: check for explicit "Answer:" pattern
    ans_match = re.search(r"Answer\s*:\s*(.+)", text, flags=re.IGNORECASE)
    if ans_match:
        return "Finish", ans_match.group(1).strip().splitlines()[0].strip()
    return "Invalid", ""


class ReActWikiEnv:
    """
    Search/Lookup/Finish environment for HotPotQA ReAct agents.
    Supports `local` mode (HotPotQA 10-paragraph distractor corpus, deterministic & offline)
    and `wikipedia` mode (live Wikipedia API with local fallback).
    """

    def __init__(self, paragraphs: List[Dict[str, str]], mode: str = "local"):
        self.paragraphs = paragraphs
        self.mode = mode
        self._title_map = {p["title"].lower(): p for p in paragraphs}
        self._titles = [p["title"] for p in paragraphs]
        self.current_page: Optional[str] = None
        self.lookup_keyword: Optional[str] = None
        self.lookup_matches: List[str] = []
        self.lookup_idx: int = 0

    def _split_sentences(self, text: str) -> List[str]:
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _search_local(self, entity: str) -> str:
        key = entity.strip().lower()
        if key in self._title_map:
            page = self._title_map[key]
            self.current_page = page["text"]
            self.lookup_keyword = None
            return page["text"]

        # Exact substring match on title if unambiguous
        substr_hits = [p for p in self.paragraphs if key and key in p["title"].lower()]
        if len(substr_hits) == 1:
            self.current_page = substr_hits[0]["text"]
            self.lookup_keyword = None
            return substr_hits[0]["text"]

        # Token overlap / fuzzy suggestions mimicking Wikipedia Search[entity] in Appendix D.1
        close = get_close_matches(entity, self._titles, n=5, cutoff=0.35)
        if not close:
            q_words = set(re.findall(r"\w+", key))
            scored = []
            for p in self.paragraphs:
                t_words = set(re.findall(r"\w+", p["title"].lower()))
                overlap = len(q_words & t_words)
                if overlap > 0:
                    scored.append((overlap, p["title"]))
            scored.sort(reverse=True)
            close = [t for _, t in scored[:5]]
        if not close:
            close = self._titles[:5]
        return f"Could not find [{entity}]. Similar: {close}"

    def _search_wikipedia(self, entity: str) -> str:
        try:
            resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": entity,
                    "format": "json",
                    "srlimit": 5,
                },
                headers={"User-Agent": "ReflexionStudyBot/1.0"},
                timeout=10,
            )
            resp.raise_for_status()
            hits = resp.json().get("query", {}).get("search", [])
            if not hits:
                return f"Could not find [{entity}]."
            top_title = hits[0]["title"]
            page_resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "prop": "extracts",
                    "exintro": True,
                    "explaintext": True,
                    "titles": top_title,
                    "format": "json",
                },
                headers={"User-Agent": "ReflexionStudyBot/1.0"},
                timeout=10,
            )
            page_resp.raise_for_status()
            pages = page_resp.json().get("query", {}).get("pages", {})
            extract = next(iter(pages.values())).get("extract", "").strip()
            if extract:
                self.current_page = extract
                self.lookup_keyword = None
                return extract[:1500]
            similar = [h["title"] for h in hits]
            return f"Could not find [{entity}]. Similar: {similar}"
        except requests.RequestException:
            return self._search_local(entity)

    def search(self, entity: str) -> str:
        if self.mode == "wikipedia":
            return self._search_wikipedia(entity)
        return self._search_local(entity)

    def lookup(self, keyword: str) -> str:
        if not self.current_page:
            return "No page is currently loaded. Use Search[entity] first."
        kw = keyword.strip().lower()
        if kw != self.lookup_keyword:
            self.lookup_keyword = kw
            self.lookup_matches = [
                sent for sent in self._split_sentences(self.current_page) if kw in sent.lower()
            ]
            self.lookup_idx = 0

        if not self.lookup_matches:
            return f"No results found for '{keyword}'."
        if self.lookup_idx >= len(self.lookup_matches):
            return "No more results."
        sent = self.lookup_matches[self.lookup_idx]
        self.lookup_idx += 1
        return f"(Result {self.lookup_idx}/{len(self.lookup_matches)}) {sent}"

    def step(self, action_type: str, arg: str) -> Tuple[str, bool, Optional[str]]:
        """Execute one ReAct action and return (observation, done, final_answer)."""
        if action_type == "Search":
            return self.search(arg), False, None
        if action_type == "Lookup":
            return self.lookup(arg), False, None
        if action_type == "Finish":
            return f"Submitted answer: {arg}", True, arg
        return (
            "Invalid action format. Use Search[entity], Lookup[keyword], or Finish[answer].",
            False,
            None,
        )
