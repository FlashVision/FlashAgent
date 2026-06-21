"""Episodic memory — stores and retrieves task episodes for experience replay."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field


class Episode(BaseModel):
    """A complete task execution episode."""

    id: str = ""
    task: str
    steps: list[dict[str, Any]] = Field(default_factory=list)
    outcome: str = ""
    success: bool = False
    start_time: float = Field(default_factory=time.time)
    end_time: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration(self) -> float:
        if self.end_time:
            return self.end_time - self.start_time
        return 0.0

    @property
    def num_steps(self) -> int:
        return len(self.steps)


class EpisodicMemory:
    """Stores completed task episodes for experience-based reasoning.

    Allows agents to learn from past successes and failures by retrieving
    similar episodes when encountering new tasks.
    """

    def __init__(self, max_episodes: int = 100):
        self.max_episodes = max_episodes
        self._episodes: list[Episode] = []
        self._current: Episode | None = None

    def start_episode(self, task: str) -> Episode:
        """Begin recording a new episode."""
        import uuid
        self._current = Episode(id=uuid.uuid4().hex[:12], task=task)
        return self._current

    def add_step(self, thought: str, action: str, observation: str,
                 metadata: dict[str, Any] | None = None) -> None:
        """Record a step in the current episode."""
        if self._current is None:
            return
        self._current.steps.append({
            "thought": thought,
            "action": action,
            "observation": observation,
            "timestamp": time.time(),
            "metadata": metadata or {},
        })

    def end_episode(self, outcome: str, success: bool = True) -> Episode | None:
        """Complete the current episode and store it."""
        if self._current is None:
            return None

        self._current.outcome = outcome
        self._current.success = success
        self._current.end_time = time.time()

        self._episodes.append(self._current)
        if len(self._episodes) > self.max_episodes:
            self._episodes = self._episodes[-self.max_episodes:]

        episode = self._current
        self._current = None
        return episode

    def search(self, query: str, top_k: int = 3, success_only: bool = False) -> list[Episode]:
        """Find similar past episodes by keyword matching."""
        query_lower = query.lower()
        candidates = self._episodes
        if success_only:
            candidates = [e for e in candidates if e.success]

        scored = []
        for ep in candidates:
            task_lower = ep.task.lower()
            score = sum(1 for word in query_lower.split() if word in task_lower)
            outcome_score = sum(1 for word in query_lower.split() if word in ep.outcome.lower())
            scored.append((score + outcome_score * 0.5, ep))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [ep for _, ep in scored[:top_k] if scored[0][0] > 0]

    def get_successful_patterns(self) -> list[dict[str, Any]]:
        """Extract common patterns from successful episodes."""
        successful = [e for e in self._episodes if e.success]
        patterns = []
        for ep in successful[-10:]:
            actions = [s["action"] for s in ep.steps]
            patterns.append({
                "task": ep.task,
                "action_sequence": actions,
                "num_steps": ep.num_steps,
                "duration": ep.duration,
            })
        return patterns

    def get_summary(self) -> dict[str, Any]:
        """Get episodic memory statistics."""
        total = len(self._episodes)
        successful = sum(1 for e in self._episodes if e.success)
        return {
            "total_episodes": total,
            "successful": successful,
            "failed": total - successful,
            "success_rate": successful / total if total > 0 else 0.0,
            "avg_steps": sum(e.num_steps for e in self._episodes) / total if total > 0 else 0.0,
        }

    def clear(self) -> None:
        self._episodes.clear()
        self._current = None

    @property
    def size(self) -> int:
        return len(self._episodes)
