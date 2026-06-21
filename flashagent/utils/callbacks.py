"""Callback system for agent lifecycle events."""

from __future__ import annotations

import logging
from abc import ABC
from typing import Any

logger = logging.getLogger(__name__)


class BaseCallback(ABC):
    """Base class for agent callbacks.

    Override methods to hook into agent lifecycle events.
    """

    def on_agent_start(self, agent_name: str, task: str) -> None:
        """Called when an agent begins a task."""
        pass

    def on_step_start(self, step: int, thought: str) -> None:
        """Called at the beginning of each step."""
        pass

    def on_tool_call(self, tool_name: str, arguments: dict[str, Any]) -> None:
        """Called when a tool is invoked."""
        pass

    def on_tool_result(self, tool_name: str, result: str, success: bool) -> None:
        """Called when a tool returns a result."""
        pass

    def on_step_end(self, step: int, observation: str) -> None:
        """Called at the end of each step."""
        pass

    def on_agent_end(self, agent_name: str, output: str, success: bool) -> None:
        """Called when an agent completes a task."""
        pass

    def on_error(self, error: Exception) -> None:
        """Called when an error occurs."""
        pass


class LoggingCallback(BaseCallback):
    """Logs all agent events to the standard logger."""

    def on_agent_start(self, agent_name: str, task: str) -> None:
        logger.info(f"[{agent_name}] Starting task: {task[:100]}")

    def on_step_start(self, step: int, thought: str) -> None:
        logger.debug(f"  Step {step}: {thought[:80]}")

    def on_tool_call(self, tool_name: str, arguments: dict[str, Any]) -> None:
        logger.info(f"  Tool call: {tool_name}({arguments})")

    def on_tool_result(self, tool_name: str, result: str, success: bool) -> None:
        status = "OK" if success else "FAIL"
        logger.info(f"  Tool result [{status}]: {result[:100]}")

    def on_agent_end(self, agent_name: str, output: str, success: bool) -> None:
        status = "completed" if success else "failed"
        logger.info(f"[{agent_name}] Task {status}.")

    def on_error(self, error: Exception) -> None:
        logger.error(f"  Error: {error}")


class CallbackManager:
    """Manages multiple callbacks and dispatches events."""

    def __init__(self):
        self._callbacks: list[BaseCallback] = []

    def add(self, callback: BaseCallback) -> None:
        self._callbacks.append(callback)

    def remove(self, callback: BaseCallback) -> None:
        self._callbacks.remove(callback)

    def fire(self, event: str, **kwargs: Any) -> None:
        """Fire an event to all registered callbacks."""
        for cb in self._callbacks:
            method = getattr(cb, event, None)
            if method:
                try:
                    method(**kwargs)
                except Exception as e:
                    logger.warning(f"Callback error in {cb.__class__.__name__}.{event}: {e}")
