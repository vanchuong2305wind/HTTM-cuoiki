import hashlib
import json
import os
import sqlite3
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional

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
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv(api_key_env, "")
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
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

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: Optional[int] = 1024,
        stop: Optional[List[str]] = None,
    ) -> LLMResponse:
        cache_key = self._make_cache_key(messages, temperature, max_tokens, stop)
        if self.cache is not None:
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
                )

        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: Dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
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
                resp = self._post(url, headers, payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    data = resp.json()
                    choice = data["choices"][0]
                    content = choice["message"].get("content") or ""
                    usage = data.get("usage") or {}
                    p_tok = int(usage.get("prompt_tokens", 0))
                    c_tok = int(usage.get("completion_tokens", 0))

                    self.num_calls += 1
                    self.total_prompt_tokens += p_tok
                    self.total_completion_tokens += c_tok

                    if self.cache is not None:
                        self.cache.set(
                            cache_key,
                            {
                                "content": content,
                                "prompt_tokens": p_tok,
                                "completion_tokens": c_tok,
                            },
                        )

                    return LLMResponse(
                        content=content,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        latency_ms=elapsed_ms,
                        cached=False,
                        model=self.model,
                    )

                # Retry on rate limit or transient server errors
                if resp.status_code in (429, 500, 502, 503, 504):
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else self.retry_base_delay * (2 ** attempt)
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                    time.sleep(min(delay, 60.0))
                    continue

                raise RuntimeError(f"LLM API error HTTP {resp.status_code}: {resp.text[:500]}")
            except requests.RequestException as exc:
                last_err = exc
                time.sleep(min(self.retry_base_delay * (2 ** attempt), 60.0))

        raise RuntimeError(f"LLM request failed after {self.max_retries} attempts: {last_err}")
