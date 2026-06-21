"""Agent execution loop — implements the Observe-Think-Act cycle."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

from flashagent.core.state import AgentStatus, StateManager

if TYPE_CHECKING:
    from flashagent.core.agent import Agent

logger = logging.getLogger(__name__)


class AgentLoop:
    """Orchestrates the agent's observe-think-act execution cycle.

    The loop repeatedly:
      1. Observes: gathers current context and tool results
      2. Thinks: queries the LLM for reasoning and action selection
      3. Acts: executes the chosen tool or returns a final answer
    """

    def __init__(self, agent: Agent, max_iterations: int = 20, verbose: bool = True):
        self.agent = agent
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.state_manager = StateManager(max_steps=max_iterations)

    async def run(self, task: str) -> str:
        """Execute the agent loop until completion or max iterations."""
        self.state_manager.start(task)
        self.agent.conversation.add_user(task)

        final_answer = ""
        iteration = 0

        while iteration < self.max_iterations:
            iteration += 1
            step_start = time.time()

            if self.verbose:
                logger.info(f"[Step {iteration}/{self.max_iterations}]")

            # THINK: get LLM response with reasoning
            self.state_manager.set_status(AgentStatus.THINKING)
            response = await self.agent.think()

            if response.is_final_answer:
                final_answer = response.content
                self.state_manager.record_step(
                    thought=response.thought,
                    action="final_answer",
                    action_input={"answer": final_answer},
                    observation="",
                    duration_ms=(time.time() - step_start) * 1000,
                )
                break

            # ACT: execute the tool call
            if response.tool_calls:
                self.state_manager.set_status(AgentStatus.ACTING)
                tool_call = response.tool_calls[0]

                if self.verbose:
                    logger.info(f"  Action: {tool_call.name}({tool_call.arguments})")

                observation = await self.agent.act(tool_call)

                # OBSERVE: feed result back
                self.state_manager.set_status(AgentStatus.OBSERVING)
                self.agent.observe(tool_call, observation)

                self.state_manager.record_step(
                    thought=response.thought,
                    action=tool_call.name,
                    action_input=tool_call.arguments,
                    observation=observation,
                    duration_ms=(time.time() - step_start) * 1000,
                )

                if self.verbose:
                    logger.info(f"  Observation: {observation[:200]}...")
            else:
                final_answer = response.content
                break

        if not final_answer:
            final_answer = "Max iterations reached without a final answer."
            self.state_manager.fail("Max iterations exceeded")
        else:
            self.state_manager.complete()

        return final_answer

    @property
    def steps(self) -> list[dict[str, Any]]:
        return [s.model_dump() for s in self.state_manager.state.steps]
