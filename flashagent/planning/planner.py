"""Base planner interface and task plan data structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field


class TaskStep(BaseModel):
    """A single step in a task plan."""

    id: int
    description: str
    dependencies: list[int] = Field(default_factory=list)
    status: str = "pending"
    result: str = ""


class TaskPlan(BaseModel):
    """A structured plan for accomplishing a task."""

    task: str
    steps: list[TaskStep] = Field(default_factory=list)
    reasoning: str = ""
    estimated_complexity: str = "medium"

    @property
    def next_step(self) -> TaskStep | None:
        for step in self.steps:
            if step.status == "pending":
                deps_met = all(
                    self.steps[d - 1].status == "completed"
                    for d in step.dependencies
                    if d <= len(self.steps)
                )
                if deps_met:
                    return step
        return None

    @property
    def is_complete(self) -> bool:
        return all(s.status == "completed" for s in self.steps)

    @property
    def progress(self) -> float:
        if not self.steps:
            return 0.0
        return sum(1 for s in self.steps if s.status == "completed") / len(self.steps)


class BasePlanner(ABC):
    """Abstract base class for planning strategies."""

    name: str = "base_planner"

    @abstractmethod
    async def plan(self, task: str, context: dict[str, Any] | None = None) -> TaskPlan:
        """Generate a plan for the given task."""
        ...

    @abstractmethod
    async def replan(self, task: str, current_plan: TaskPlan,
                     feedback: str) -> TaskPlan:
        """Revise the plan based on execution feedback."""
        ...

    def format_prompt(self, task: str, context: dict[str, Any] | None = None) -> str:
        """Format the planning prompt (override in subclasses)."""
        return f"Plan how to accomplish: {task}"
