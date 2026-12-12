import hashlib
import json
import os
import re
import sqlite3
import time
from abc import ABC, abstractmethod
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlsplit

import requests

from src.core.types import LLMResponse


class BaseLLMClient(ABC):
    @abstractmethod
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: Optional[int] = 1024,
        stop: Optional[List[str]] = None,
    ) -> LLMResponse:
        """Send chat messages. Pass None to use the provider's output limit."""


class LLMRateLimitError(RuntimeError):
    def __init__(self, retry_after: Optional[int]):
        super().__init__("The model provider returned HTTP 429.")
        self.retry_after = retry_after


class DiskCache:
    """SQLite key-value cache to avoid repeated API calls across reruns."""

    def __init__(self, db_path: str):
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(path)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    response_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, key: str) -> Optional[Dict]:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT response_json FROM llm_cache WHERE cache_key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def set(self, key: str, value: Dict) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO llm_cache (cache_key, response_json, created_at) VALUES (?, ?, ?)",
                (key, json.dumps(value, ensure_ascii=False), time.time()),
            )
            conn.commit()


class OpenAICompatClient(BaseLLMClient):
    """
    OpenAI-compatible Chat Completions client.
    Works with OpenAI, Gemini (OpenAI endpoint), Groq, OpenRouter, DeepSeek, and Ollama.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        cache_path: Optional[str] = "results/cache/llm_cache.sqlite",
        timeout: float = 90.0,
        max_retries: int = 5,
        retry_base_delay: float = 2.0,
        extra_headers: Optional[Dict[str, str]] = None,
        reasoning_effort: Optional[str] = None,
        fallback_api_keys: Optional[List[str]] = None,
        max_retry_wait: Optional[float] = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv(api_key_env, "")
        self.api_key_env = api_key_env
        self.fallback_api_keys = list(fallback_api_keys or [])
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.max_retry_wait = max_retry_wait
        self.extra_headers = extra_headers or {}
        self.reasoning_effort = reasoning_effort
        self.cache = DiskCache(cache_path) if cache_path else None

        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.num_calls = 0
        self.num_cache_hits = 0

    def _make_cache_key(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: Optional[int],
        stop: Optional[List[str]],
    ) -> str:
        payload = {
            "base_url": self.base_url,
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stop": stop,
        }
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _post(self, url: str, headers: Dict[str, str], payload: Dict) -> requests.Response:
        return requests.post(url, headers=headers, json=payload, timeout=self.timeout)

    def search_web(self, question: str) -> LLMResponse:
        query = self.chat([
            {"role": "system", "content": (
                "Rewrite the input question as a concise English web search query. "
                "Return search terms only, without answering. The Vietnamese interrogative 'ai' means 'who'. "
                "For questions about the winner of an event, add 'official final results'. Preserve the year and event name."
            )},
            {"role": "user", "content": question},
        ], max_tokens=256)
        terms = query.content.strip() or question
        result = self.chat([
            {"role": "user", "content": (
                f"Today's date is {date.today().isoformat()}. Search the web for: {terms}. "
                "Use browser search to verify current facts, even if they differ from prior knowledge. "
                "Open an authoritative source with the answer, preferably the publisher or event organizer. "
                "For event results, open the official report or standings and skip forecasts or previews."
            )},
        ], max_tokens=1400, browser_search=True)
        result.prompt_tokens += query.prompt_tokens
        result.completion_tokens += query.completion_tokens
        return result

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: Optional[int] = 1024,
        stop: Optional[List[str]] = None,
        *,
        browser_search: bool = False,
    ) -> LLMResponse:
        cache_key = self._make_cache_key(messages, temperature, max_tokens, stop)
        if self.cache is not None and not browser_search:
            cached = self.cache.get(cache_key)
            if cached is not None:
                self.num_cache_hits += 1
                self.total_prompt_tokens += cached.get("prompt_tokens", 0)
                self.total_completion_tokens += cached.get("completion_tokens", 0)
                return LLMResponse(
                    content=cached["content"],
                    prompt_tokens=cached.get("prompt_tokens", 0),
                    completion_tokens=cached.get("completion_tokens", 0),
                    latency_ms=0.0,
                    cached=True,
                    model=self.model,
                    finish_reason=cached.get("finish_reason"),
                )

        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: Dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if browser_search:
            payload.update(tools=[{"type": "browser_search"}], tool_choice="required", max_completion_tokens=max_tokens)
        elif max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        if stop:
            payload["stop"] = stop

        url = f"{self.base_url}/chat/completions"
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                keys = list(dict.fromkeys([self.api_key, *self.fallback_api_keys]))
                rate_limited = None
                for key in keys:
                    if key:
                        headers["Authorization"] = f"Bearer {key}"
                    resp = self._post(url, headers, payload)
                    if resp.status_code == 429:
                        rate_limited = resp
                    if resp.status_code not in (401, 403, 429):
                        if resp.status_code == 200 and key != self.api_key:
                            self.fallback_api_keys = [other for other in keys if other and other != key]
                            self.api_key = key
                        break
                else:
                    if rate_limited is not None:
                        resp = rate_limited
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    data = resp.json()
                    choice = data["choices"][0]
                    message = choice["message"]
                    content = message.get("content") or ""
                    usage = data.get("usage") or {}
                    p_tok = int(usage.get("prompt_tokens", 0))
                    c_tok = int(usage.get("completion_tokens", 0))

                    self.num_calls += 1
                    self.total_prompt_tokens += p_tok
                    self.total_completion_tokens += c_tok

                    if self.cache is not None and not browser_search:
                        self.cache.set(
                            cache_key,
                            {
                                "content": content,
                                "prompt_tokens": p_tok,
                                "completion_tokens": c_tok,
                                "finish_reason": choice.get("finish_reason"),
                            },
                        )

                    return LLMResponse(
                        content=content,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        latency_ms=elapsed_ms,
                        cached=False,
                        model=self.model,
                        sources=_opened_web_sources(message) if browser_search else [],
                        finish_reason=choice.get("finish_reason"),
                    )

                # Retry on rate limit or transient server errors
                if resp.status_code in (429, 500, 502, 503, 504):
                    retry_header = resp.headers.get("Retry-After", "")
                    retry_after = int(retry_header) if retry_header.isdigit() else None
                    delay = retry_after if retry_after is not None else self.retry_base_delay * (2 ** attempt)
                    if resp.status_code == 429 and (
                        attempt + 1 == self.max_retries
                        or (self.max_retry_wait is not None and delay > self.max_retry_wait)
                    ):
                        raise LLMRateLimitError(retry_after)
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                    if attempt + 1 < self.max_retries:
                        time.sleep(min(delay, self.max_retry_wait if self.max_retry_wait is not None else 60.0))
                    continue

                raise RuntimeError(f"LLM API error HTTP {resp.status_code}: {resp.text[:500]}")
            except requests.RequestException as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(self.retry_base_delay * (2 ** attempt), 60.0))

        raise RuntimeError(f"LLM request failed after {self.max_retries} attempts: {last_err}")


def _opened_web_sources(message: Dict) -> List[Dict[str, str]]:
    sources = {}
    titles = {}
    for tool in message.get("executed_tools") or []:
        action = tool.get("name")
        for result in (tool.get("search_results") or {}).get("results") or []:
            url = result.get("url") or ""
            if action == "browser.search" and url and result.get("title"):
                titles[url] = result["title"]
            if action not in ("browser.open", "browser.find"):
                continue
            content = re.sub(r"^L\d+: ?", "", result.get("content") or "", flags=re.MULTILINE).strip()
            try:
                parsed = urlsplit(url)
                if parsed.scheme != "https" or not parsed.hostname or parsed.username or not content:
                    continue
            except ValueError:
                continue
            if url not in sources:
                sources[url] = {"title": titles.get(url) or result.get("title") or parsed.hostname, "url": url, "text": ""}
            previous = sources[url]["text"]
            if content not in previous:
                sources[url]["text"] = (previous + "\n\n" + content).strip()[:14000]
    return list(sources.values())[:4]
