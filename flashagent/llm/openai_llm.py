"""OpenAI API LLM wrapper with function calling support."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from typing import Any

from flashagent.llm.base import BaseLLM

logger = logging.getLogger(__name__)


class OpenAILLM(BaseLLM):
    """OpenAI-compatible LLM provider (supports OpenAI, Azure, local API servers)."""

    def __init__(self, model: str = "gpt-4o", temperature: float = 0.7,
                 max_tokens: int = 4096, timeout: float = 60.0,
                 api_key: str | None = None, base_url: str | None = None, **kwargs: Any):
        super().__init__(model=model, temperature=temperature,
                         max_tokens=max_tokens, timeout=timeout, **kwargs)
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self._client = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError:
                raise ImportError(
                    "openai package required. Install with: pip install flashagent[openai]"
                )
            kwargs: dict[str, Any] = {"api_key": self.api_key, "timeout": self.timeout}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = AsyncOpenAI(**kwargs)
        return self._client

    async def generate(self, messages: list[dict[str, Any]],
                       tools: list[dict[str, Any]] | None = None,
                       **kwargs: Any) -> dict[str, Any]:
        client = self._get_client()

        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        if tools:
            request_kwargs["tools"] = self._format_tools(tools)
            request_kwargs["tool_choice"] = "auto"

        request_kwargs.update(kwargs)

        response = await client.chat.completions.create(**request_kwargs)
        return self._parse_response(response)

    async def stream(self, messages: list[dict[str, Any]],  # type: ignore[override]
                     tools: list[dict[str, Any]] | None = None,
                     **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        client = self._get_client()

        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }

        if tools:
            request_kwargs["tools"] = self._format_tools(tools)

        request_kwargs.update(kwargs)

        stream = await client.chat.completions.create(**request_kwargs)
        async for chunk in stream:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                yield {"content": delta.content, "done": False}
        yield {"content": "", "done": True}

    def _format_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert internal tool schema to OpenAI function format."""
        formatted = []
        for tool in tools:
            formatted.append({
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
                },
            })
        return formatted

    def _parse_response(self, response: Any) -> dict[str, Any]:
        """Parse OpenAI response into standard format."""
        choice = response.choices[0]
        message = choice.message

        result: dict[str, Any] = {
            "content": message.content or "",
            "tool_calls": [],
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                "total_tokens": response.usage.total_tokens if response.usage else 0,
            },
        }

        if message.tool_calls:
            import json
            for tc in message.tool_calls:
                args = tc.function.arguments
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}
                result["tool_calls"].append({
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": args,
                })

        return result
