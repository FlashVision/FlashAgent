"""Multi-agent crew orchestration — teams of agents collaborating on tasks."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class CrewMember(BaseModel):
    """A member of the agent crew with a defined role."""

    agent: Any
    role: str = "worker"
    backstory: str = ""
    can_delegate: bool = False

    model_config = {"arbitrary_types_allowed": True}


class CrewResult(BaseModel):
    """Result from a crew execution."""

    task: str
    final_output: str
    agent_outputs: dict[str, str] = Field(default_factory=dict)
    rounds: int = 0
    total_steps: int = 0


class Crew:
    """Multi-agent crew that collaborates to solve complex tasks.

    Supports:
      - Sequential execution (agents work in order)
      - Parallel execution (agents work simultaneously)
      - Hierarchical execution (coordinator delegates to workers)
    """

    def __init__(self, agents: list[Any] | None = None, mode: str = "sequential",
                 max_rounds: int = 5, verbose: bool = True):
        self.members: list[CrewMember] = []
        self.mode = mode
        self.max_rounds = max_rounds
        self.verbose = verbose
        self._shared_context: dict[str, Any] = {}

        if agents:
            for agent in agents:
                self.add_agent(agent)

    def add_agent(self, agent: Any, role: str = "worker",
                  backstory: str = "", can_delegate: bool = False) -> None:
        """Add an agent to the crew."""
        member = CrewMember(
            agent=agent, role=role, backstory=backstory, can_delegate=can_delegate
        )
        self.members.append(member)

    @property
    def coordinator(self) -> CrewMember | None:
        """Get the coordinator agent if any."""
        for m in self.members:
            if m.role == "coordinator":
                return m
        return None

    async def run(self, task: str) -> CrewResult:
        """Execute the crew on a task using configured mode."""
        if not self.members:
            raise RuntimeError("Crew has no agents.")

        if self.mode == "sequential":
            return await self._run_sequential(task)
        elif self.mode == "parallel":
            return await self._run_parallel(task)
        elif self.mode == "hierarchical":
            return await self._run_hierarchical(task)
        else:
            return await self._run_sequential(task)

    async def _run_sequential(self, task: str) -> CrewResult:
        """Run agents sequentially, each building on previous output."""
        outputs: dict[str, str] = {}
        current_input = task

        for i, member in enumerate(self.members):
            if self.verbose:
                logger.info(f"[Crew] Agent '{member.agent.name}' working on task...")

            context_prompt = (
                f"Task: {current_input}\n\n"
                f"Previous context: {outputs}" if outputs else f"Task: {current_input}"
            )

            result = await member.agent.run(context_prompt)
            outputs[member.agent.name] = result
            current_input = result

        final_output = list(outputs.values())[-1] if outputs else ""
        return CrewResult(
            task=task,
            final_output=final_output,
            agent_outputs=outputs,
            rounds=1,
            total_steps=len(self.members),
        )

    async def _run_parallel(self, task: str) -> CrewResult:
        """Run all agents in parallel on the same task."""
        tasks = [member.agent.run(task) for member in self.members]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        outputs: dict[str, str] = {}
        for member, result in zip(self.members, results):
            if isinstance(result, Exception):
                outputs[member.agent.name] = f"Error: {result}"
            else:
                outputs[member.agent.name] = result

        combined = "\n\n".join(f"[{name}]: {output}" for name, output in outputs.items())
        return CrewResult(
            task=task,
            final_output=combined,
            agent_outputs=outputs,
            rounds=1,
            total_steps=len(self.members),
        )

    async def _run_hierarchical(self, task: str) -> CrewResult:
        """Coordinator delegates subtasks to worker agents."""
        coord = self.coordinator
        if coord is None:
            return await self._run_sequential(task)

        workers = [m for m in self.members if m.role == "worker"]
        if not workers:
            return await self._run_sequential(task)

        delegation_prompt = (
            f"You are coordinating a team. Task: {task}\n"
            f"Available workers: {[w.agent.name + ' - ' + w.agent.description for w in workers]}\n"
            "Decide how to delegate subtasks. Provide your final synthesized answer."
        )

        coord_result = await coord.agent.run(delegation_prompt)

        outputs: dict[str, str] = {"coordinator": coord_result}
        for worker in workers:
            worker_task = f"Your coordinator says: {coord_result}\nOriginal task: {task}\nDo your part."
            worker_result = await worker.agent.run(worker_task)
            outputs[worker.agent.name] = worker_result

        synthesis_prompt = (
            f"Task: {task}\n"
            f"Team outputs: {outputs}\n"
            "Synthesize a final comprehensive answer."
        )
        final = await coord.agent.run(synthesis_prompt)

        return CrewResult(
            task=task,
            final_output=final,
            agent_outputs=outputs,
            rounds=2,
            total_steps=len(self.members) + 2,
        )
