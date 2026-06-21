"""Base Tool interface for FlashAgent."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseTool(ABC):
    """Abstract base class for all agent tools.

    Tools provide agents with capabilities to interact with the external world.
    Each tool must define its name, description, parameters, and execute method.
    """

    name: str = "base_tool"
    description: str = "A base tool"
    parameters: dict[str, Any] = {}

    @abstractmethod
    async def execute(self, **kwargs: Any) -> str:
        """Execute the tool with given parameters.

        Returns:
            String result of the tool execution.
        """
        ...

    def to_schema(self) -> dict[str, Any]:
        """Convert tool to JSON schema for LLM function calling."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self._build_parameters_schema(),
        }

    def _build_parameters_schema(self) -> dict[str, Any]:
        """Build OpenAI-compatible parameters schema."""
        properties = {}
        required = []

        for param_name, param_info in self.parameters.items():
            if isinstance(param_info, dict):
                properties[param_name] = param_info
                if param_info.get("required", False):
                    required.append(param_name)
            else:
                properties[param_name] = {
                    "type": "string",
                    "description": str(param_info),
                }
                required.append(param_name)

        return {
            "type": "object",
            "properties": properties,
            "required": required,
        }

    def validate_input(self, **kwargs: Any) -> bool:
        """Validate tool input parameters."""
        for param_name, param_info in self.parameters.items():
            if isinstance(param_info, dict) and param_info.get("required", False):
                if param_name not in kwargs:
                    return False
        return True

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"


class Tool(BaseTool):
    """Convenience class to create tools from functions."""

    def __init__(self, name: str, description: str, func: Any,
                 parameters: dict[str, Any] | None = None):
        self.name = name
        self.description = description
        self.parameters = parameters or {}
        self._func = func

    async def execute(self, **kwargs: Any) -> str:
        import asyncio
        import inspect

        if inspect.iscoroutinefunction(self._func):
            result = await self._func(**kwargs)
        else:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, lambda: self._func(**kwargs))

        return str(result)
