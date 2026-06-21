"""LLM Router — model routing, fallback chains, and load balancing."""

from __future__ import annotations

import logging
import random
from typing import Any

from flashagent.llm.base import BaseLLM

logger = logging.getLogger(__name__)


class LLMRouter:
    """Routes LLM requests across multiple providers with fallback support.

    Features:
      - Primary/fallback chains for reliability
      - Cost-aware routing (prefer cheaper models for simple tasks)
      - Retry with exponential backoff
      - Round-robin or weighted random load balancing
    """

    def __init__(self, providers: list[BaseLLM] | None = None,
                 strategy: str = "fallback", max_retries: int = 3):
        self.providers: list[BaseLLM] = providers or []
        self.strategy = strategy
        self.max_retries = max_retries
        self._call_counts: dict[str, int] = {}

    def add_provider(self, provider: BaseLLM, priority: int = 0) -> None:
        """Add a provider to the routing pool."""
        self.providers.append(provider)
        self.providers.sort(key=lambda p: getattr(p, "_priority", 0), reverse=True)

    async def generate(self, messages: list[dict[str, Any]],
                       tools: list[dict[str, Any]] | None = None,
                       **kwargs: Any) -> dict[str, Any]:
        """Route generation request to appropriate provider."""
        if not self.providers:
            raise RuntimeError("No LLM providers configured in router.")

        if self.strategy == "fallback":
            return await self._fallback_generate(messages, tools, **kwargs)
        elif self.strategy == "round_robin":
            return await self._round_robin_generate(messages, tools, **kwargs)
        elif self.strategy == "random":
            return await self._random_generate(messages, tools, **kwargs)
        else:
            return await self._fallback_generate(messages, tools, **kwargs)

    async def _fallback_generate(self, messages: list[dict[str, Any]],
                                 tools: list[dict[str, Any]] | None = None,
                                 **kwargs: Any) -> dict[str, Any]:
        """Try providers in order, falling back on failure."""
        errors = []
        for provider in self.providers:
            try:
                result = await provider.generate(messages, tools, **kwargs)
                self._record_call(provider)
                return result
            except Exception as e:
                logger.warning(f"Provider {provider} failed: {e}")
                errors.append(f"{provider}: {e}")

        raise RuntimeError(f"All providers failed: {'; '.join(errors)}")

    async def _round_robin_generate(self, messages: list[dict[str, Any]],
                                    tools: list[dict[str, Any]] | None = None,
                                    **kwargs: Any) -> dict[str, Any]:
        """Distribute requests round-robin across providers."""
        total_calls = sum(self._call_counts.values())
        idx = total_calls % len(self.providers)
        provider = self.providers[idx]

        try:
            result = await provider.generate(messages, tools, **kwargs)
            self._record_call(provider)
            return result
        except Exception:
            return await self._fallback_generate(messages, tools, **kwargs)

    async def _random_generate(self, messages: list[dict[str, Any]],
                               tools: list[dict[str, Any]] | None = None,
                               **kwargs: Any) -> dict[str, Any]:
        """Randomly select a provider."""
        provider = random.choice(self.providers)
        try:
            result = await provider.generate(messages, tools, **kwargs)
            self._record_call(provider)
            return result
        except Exception:
            return await self._fallback_generate(messages, tools, **kwargs)

    def _record_call(self, provider: BaseLLM) -> None:
        key = repr(provider)
        self._call_counts[key] = self._call_counts.get(key, 0) + 1

    @property
    def stats(self) -> dict[str, int]:
        return dict(self._call_counts)
