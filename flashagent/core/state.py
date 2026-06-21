"""Agent state management — tracks lifecycle, context, and execution state."""

from __future__ import annotations

import time
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AgentStatus(str, Enum):
    IDLE = "idle"
    THINKING = "thinking"
    ACTING = "acting"
    OBSERVING = "observing"
    WAITING = "waiting"
    COMPLETED = "completed"
    ERROR = "error"


class StepRecord(BaseModel):
    """Record of a single agent step."""

    step_number: int
    thought: str = ""
    action: str = ""
    action_input: dict[str, Any] = Field(default_factory=dict)
    observation: str = ""
    timestamp: float = Field(default_factory=time.time)
    duration_ms: float = 0.0


class AgentState(BaseModel):
    """Full state snapshot for an agent."""

    status: AgentStatus = AgentStatus.IDLE
    current_step: int = 0
    max_steps: int = 20
    task: str = ""
    plan: list[str] = Field(default_factory=list)
    steps: list[StepRecord] = Field(default_factory=list)
    context: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    start_time: float | None = None
    end_time: float | None = None

    @property
    def is_running(self) -> bool:
        return self.status in (AgentStatus.THINKING, AgentStatus.ACTING, AgentStatus.OBSERVING)

    @property
    def is_done(self) -> bool:
        return self.status in (AgentStatus.COMPLETED, AgentStatus.ERROR)

    @property
    def elapsed_seconds(self) -> float:
        if self.start_time is None:
            return 0.0
        end = self.end_time or time.time()
        return end - self.start_time

    def add_step(self, step: StepRecord) -> None:
        self.steps.append(step)
        self.current_step = step.step_number

    @property
    def last_step(self) -> StepRecord | None:
        return self.steps[-1] if self.steps else None


class StateManager:
    """Manages agent state transitions and history."""

    def __init__(self, max_steps: int = 20):
        self._state = AgentState(max_steps=max_steps)
        self._history: list[AgentState] = []

    @property
    def state(self) -> AgentState:
        return self._state

    def start(self, task: str) -> None:
        self._state.task = task
        self._state.status = AgentStatus.THINKING
        self._state.start_time = time.time()

    def set_status(self, status: AgentStatus) -> None:
        self._state.status = status

    def record_step(self, thought: str, action: str, action_input: dict[str, Any],
                    observation: str, duration_ms: float = 0.0) -> StepRecord:
        step = StepRecord(
            step_number=self._state.current_step + 1,
            thought=thought,
            action=action,
            action_input=action_input,
            observation=observation,
            duration_ms=duration_ms,
        )
        self._state.add_step(step)
        return step

    def complete(self) -> None:
        self._state.status = AgentStatus.COMPLETED
        self._state.end_time = time.time()
        self._history.append(self._state.model_copy(deep=True))

    def fail(self, error: str) -> None:
        self._state.errors.append(error)
        self._state.status = AgentStatus.ERROR
        self._state.end_time = time.time()

    def should_stop(self) -> bool:
        return self._state.current_step >= self._state.max_steps

    def reset(self) -> None:
        self._state = AgentState(max_steps=self._state.max_steps)
