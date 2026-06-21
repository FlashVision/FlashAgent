"""Base LLM interface for FlashAgent."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseLLM(ABC):
    """Abstract base class for all LLM providers.

    All LLM implementations must support async generation with
    optional tool schemas for function calling.
    """

    def __init__(self, model: str, temperature: float = 0.7, max_tokens: int = 4096,
                 timeout: float = 60.0, **kwargs: Any):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.extra_config = kwargs

    @abstractmethod
    async def generate(self, messages: list[dict[str, Any]],
                       tools: list[dict[str, Any]] | None = None,
                       **kwargs: Any) -> dict[str, Any]:
        """Generate a response from the LLM.

        Args:
            messages: List of conversation messages in standard format.
            tools: Optional list of tool schemas for function calling.

        Returns:
            Dictionary with keys: content, tool_calls (optional), usage (optional).
        """
        ...

    @abstractmethod
    async def stream(self, messages: list[dict[str, Any]],
                     tools: list[dict[str, Any]] | None = None,
                     **kwargs: Any) -> Any:
        """Stream a response from the LLM (yields chunks)."""
        ...

    def count_tokens(self, text: str) -> int:
        """Approximate token count. Override for provider-specific counting."""
        return len(text.split()) * 4 // 3

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model!r})"
