"""Multi-agent consensus and voting mechanisms."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class Vote(BaseModel):
    """A single agent's vote/response."""

    agent_name: str
    response: str
    confidence: float = 1.0
    reasoning: str = ""


class ConsensusResult(BaseModel):
    """Result of a consensus process."""

    method: str
    final_answer: str
    votes: list[Vote] = Field(default_factory=list)
    agreement_score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConsensusManager:
    """Multi-agent consensus for improved reliability.

    Methods:
      - majority_vote: Most common answer wins
      - weighted_vote: Confidence-weighted voting
      - debate: Agents discuss until convergence
      - best_of_n: Run N times, pick highest quality
    """

    def __init__(self, method: str = "majority_vote", min_agreement: float = 0.6):
        self.method = method
        self.min_agreement = min_agreement

    async def reach_consensus(self, task: str, agents: list[Any],
                              method: str | None = None) -> ConsensusResult:
        """Have multiple agents solve the task and reach consensus."""
        method = method or self.method

        # Collect responses from all agents
        votes = await self._collect_votes(task, agents)

        if method == "majority_vote":
            return self._majority_vote(votes)
        elif method == "weighted_vote":
            return self._weighted_vote(votes)
        elif method == "best_of_n":
            return self._best_of_n(votes)
        else:
            return self._majority_vote(votes)

    async def _collect_votes(self, task: str, agents: list[Any]) -> list[Vote]:
        """Collect responses from all agents."""
        import asyncio
        tasks = [agent.run(task) for agent in agents]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        votes = []
        for agent, result in zip(agents, results):
            if isinstance(result, Exception):
                logger.warning(f"Agent {agent.name} failed: {result}")
                continue
            votes.append(Vote(
                agent_name=agent.name,
                response=result,
                confidence=1.0,
            ))

        return votes

    def _majority_vote(self, votes: list[Vote]) -> ConsensusResult:
        """Simple majority vote — most common response wins."""
        if not votes:
            return ConsensusResult(method="majority_vote", final_answer="No responses.", votes=[])

        # Normalize responses for comparison
        normalized = [self._normalize(v.response) for v in votes]
        counter = Counter(normalized)
        most_common, count = counter.most_common(1)[0]

        # Find the original (non-normalized) response
        for vote in votes:
            if self._normalize(vote.response) == most_common:
                final_answer = vote.response
                break
        else:
            final_answer = votes[0].response

        agreement = count / len(votes)
        return ConsensusResult(
            method="majority_vote",
            final_answer=final_answer,
            votes=votes,
            agreement_score=agreement,
        )

    def _weighted_vote(self, votes: list[Vote]) -> ConsensusResult:
        """Confidence-weighted voting."""
        if not votes:
            return ConsensusResult(method="weighted_vote", final_answer="No responses.", votes=[])

        scored: dict[str, float] = {}
        response_map: dict[str, str] = {}

        for vote in votes:
            key = self._normalize(vote.response)
            scored[key] = scored.get(key, 0) + vote.confidence
            response_map[key] = vote.response

        best_key = max(scored, key=scored.get)
        total_weight = sum(v.confidence for v in votes)
        agreement = scored[best_key] / total_weight if total_weight > 0 else 0

        return ConsensusResult(
            method="weighted_vote",
            final_answer=response_map[best_key],
            votes=votes,
            agreement_score=agreement,
        )

    def _best_of_n(self, votes: list[Vote]) -> ConsensusResult:
        """Pick the longest/most detailed response (heuristic for quality)."""
        if not votes:
            return ConsensusResult(method="best_of_n", final_answer="No responses.", votes=[])

        best = max(votes, key=lambda v: len(v.response) * v.confidence)
        return ConsensusResult(
            method="best_of_n",
            final_answer=best.response,
            votes=votes,
            agreement_score=1.0 / len(votes),
        )

    def _normalize(self, text: str) -> str:
        """Normalize response for comparison."""
        return " ".join(text.lower().strip().split()[:50])
