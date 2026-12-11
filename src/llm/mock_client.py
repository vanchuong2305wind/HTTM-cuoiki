from typing import Callable, Dict, List, Optional, Union

from src.core.types import LLMResponse
from src.llm.client import BaseLLMClient


class MockLLMClient(BaseLLMClient):
    """Deterministic mock client for unit tests and offline pipeline verification."""

    def __init__(
        self,
        responses: Optional[Union[List[str], Callable[[List[Dict[str, str]]], str]]] = None,
        model: str = "mock-llm",
    ):
        self.responses = responses
        self.model = model
        self.calls: List[List[Dict[str, str]]] = []
        self._idx = 0

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: Optional[int] = 1024,
        stop: Optional[List[str]] = None,
    ) -> LLMResponse:
        self.calls.append(messages)
        if callable(self.responses):
            text = self.responses(messages)
        elif isinstance(self.responses, list) and self.responses:
            pos = min(self._idx, len(self.responses) - 1)
            text = self.responses[pos]
            self._idx += 1
        else:
            text = ""

        p_tok = sum(len(m.get("content", "").split()) for m in messages)
        c_tok = len(text.split())
        return LLMResponse(
            content=text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=1.0,
            cached=False,
            model=self.model,
        )
