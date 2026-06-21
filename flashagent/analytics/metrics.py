"""Agent performance metrics — task completion, efficiency, and cost tracking."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field


class StepMetric(BaseModel):
    """Metrics for a single agent step."""

    step_number: int
    action: str
    latency_ms: float
    tokens_used: int = 0
    cost_usd: float = 0.0
    success: bool = True


class TaskMetric(BaseModel):
    """Metrics for a complete task execution."""

    task_id: str
    agent_name: str
    total_steps: int = 0
    total_tool_calls: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    success: bool = True
    steps: list[StepMetric] = Field(default_factory=list)


class AgentMetrics:
    """Tracks and reports agent performance metrics.

    Records per-step and per-task metrics including:
      - Latency (time per step, total time)
      - Token usage and cost
      - Tool call frequency and success rates
      - Task completion rates
    """

    TOKEN_COSTS = {
        "gpt-4o": {"input": 2.50 / 1_000_000, "output": 10.00 / 1_000_000},
        "gpt-4o-mini": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
        "gpt-3.5-turbo": {"input": 0.50 / 1_000_000, "output": 1.50 / 1_000_000},
    }

    def __init__(self):
        self._tasks: list[TaskMetric] = []
        self._current_task: TaskMetric | None = None
        self._start_time: float = 0.0

    def start_task(self, task_id: str, agent_name: str) -> None:
        """Begin tracking a new task."""
        self._current_task = TaskMetric(task_id=task_id, agent_name=agent_name)
        self._start_time = time.time()

    def record_step(self, action: str, latency_ms: float,
                    tokens_used: int = 0, model: str = "", success: bool = True) -> None:
        """Record metrics for a single step."""
        if self._current_task is None:
            return

        cost = self._estimate_cost(tokens_used, model)
        step = StepMetric(
            step_number=len(self._current_task.steps) + 1,
            action=action,
            latency_ms=latency_ms,
            tokens_used=tokens_used,
            cost_usd=cost,
            success=success,
        )
        self._current_task.steps.append(step)
        self._current_task.total_steps += 1
        self._current_task.total_tokens += tokens_used
        self._current_task.total_cost_usd += cost

        if action != "think":
            self._current_task.total_tool_calls += 1

    def end_task(self, success: bool = True) -> TaskMetric | None:
        """Complete the current task and finalize metrics."""
        if self._current_task is None:
            return None

        self._current_task.success = success
        self._current_task.total_latency_ms = (time.time() - self._start_time) * 1000
        self._tasks.append(self._current_task)

        result = self._current_task
        self._current_task = None
        return result

    def _estimate_cost(self, tokens: int, model: str) -> float:
        """Estimate cost based on token usage and model."""
        if model in self.TOKEN_COSTS:
            avg_rate = (
                self.TOKEN_COSTS[model]["input"] + self.TOKEN_COSTS[model]["output"]
            ) / 2
            return tokens * avg_rate
        return 0.0

    @property
    def summary(self) -> dict[str, Any]:
        """Get aggregate metrics summary."""
        if not self._tasks:
            return {"total_tasks": 0}

        total = len(self._tasks)
        successful = sum(1 for t in self._tasks if t.success)
        total_cost = sum(t.total_cost_usd for t in self._tasks)
        total_tokens = sum(t.total_tokens for t in self._tasks)
        latencies = [t.total_latency_ms for t in self._tasks]
        steps = [t.total_steps for t in self._tasks]

        return {
            "total_tasks": total,
            "success_rate": successful / total,
            "total_cost_usd": round(total_cost, 4),
            "total_tokens": total_tokens,
            "avg_latency_ms": sum(latencies) / len(latencies),
            "avg_steps_per_task": sum(steps) / len(steps),
            "p50_latency_ms": sorted(latencies)[len(latencies) // 2],
            "p95_latency_ms": sorted(latencies)[int(len(latencies) * 0.95)] if len(latencies) > 1 else latencies[0],
        }

    @property
    def history(self) -> list[TaskMetric]:
        return self._tasks
