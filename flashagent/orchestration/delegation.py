"""Task delegation between agents in multi-agent systems."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class DelegationRequest(BaseModel):
    """A request to delegate a subtask to another agent."""

    from_agent: str
    to_agent: str
    subtask: str
    context: str = ""
    priority: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class DelegationResult(BaseModel):
    """Result of a delegated task."""

    request: DelegationRequest
    output: str
    success: bool = True
    error: str = ""


class DelegationManager:
    """Manages task delegation between agents.

    Handles:
      - Matching subtasks to the most capable agent
      - Queueing and prioritizing delegations
      - Tracking delegation chains (preventing infinite loops)
      - Aggregating results from delegated tasks
    """

    def __init__(self, agents: dict[str, Any] | None = None, max_depth: int = 3):
        self.agents: dict[str, Any] = agents or {}
        self.max_depth = max_depth
        self._history: list[DelegationResult] = []
        self._active_chains: dict[str, int] = {}

    def register_agent(self, name: str, agent: Any) -> None:
        """Register an agent for delegation."""
        self.agents[name] = agent

    async def delegate(self, from_agent: str, to_agent: str,
                       subtask: str, context: str = "") -> DelegationResult:
        """Delegate a subtask from one agent to another."""
        chain_key = f"{from_agent}->{to_agent}"
        depth = self._active_chains.get(chain_key, 0)

        if depth >= self.max_depth:
            return DelegationResult(
                request=DelegationRequest(from_agent=from_agent, to_agent=to_agent, subtask=subtask),
                output="",
                success=False,
                error=f"Max delegation depth ({self.max_depth}) exceeded.",
            )

        if to_agent not in self.agents:
            return DelegationResult(
                request=DelegationRequest(from_agent=from_agent, to_agent=to_agent, subtask=subtask),
                output="",
                success=False,
                error=f"Agent '{to_agent}' not found. Available: {list(self.agents.keys())}",
            )

        self._active_chains[chain_key] = depth + 1
        logger.info(f"[Delegation] {from_agent} -> {to_agent}: {subtask[:50]}...")

        try:
            target_agent = self.agents[to_agent]
            prompt = f"Delegated task from {from_agent}:\n{subtask}"
            if context:
                prompt += f"\n\nContext: {context}"

            output = await target_agent.run(prompt)
            result = DelegationResult(
                request=DelegationRequest(
                    from_agent=from_agent, to_agent=to_agent,
                    subtask=subtask, context=context
                ),
                output=output,
                success=True,
            )
        except Exception as e:
            result = DelegationResult(
                request=DelegationRequest(
                    from_agent=from_agent, to_agent=to_agent, subtask=subtask
                ),
                output="",
                success=False,
                error=str(e),
            )
        finally:
            self._active_chains[chain_key] = depth

        self._history.append(result)
        return result

    def find_best_agent(self, subtask: str, exclude: list[str] | None = None) -> str | None:
        """Find the most suitable agent for a subtask (keyword matching)."""
        exclude = exclude or []
        best_agent = None
        best_score = -1

        subtask_lower = subtask.lower()
        for name, agent in self.agents.items():
            if name in exclude:
                continue
            desc = getattr(agent, "description", "").lower()
            score = sum(1 for word in subtask_lower.split() if word in desc)
            if score > best_score:
                best_score = score
                best_agent = name

        return best_agent

    @property
    def history(self) -> list[DelegationResult]:
        return self._history

    @property
    def stats(self) -> dict[str, Any]:
        total = len(self._history)
        successful = sum(1 for r in self._history if r.success)
        return {
            "total_delegations": total,
            "successful": successful,
            "failed": total - successful,
            "success_rate": successful / total if total > 0 else 0.0,
        }
