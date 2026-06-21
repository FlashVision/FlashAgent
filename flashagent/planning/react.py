"""ReAct (Reasoning + Acting) planning strategy."""

from __future__ import annotations

import logging
from typing import Any

from flashagent.planning.planner import BasePlanner, TaskPlan, TaskStep

logger = logging.getLogger(__name__)

REACT_SYSTEM_PROMPT = """You are an AI agent that follows the ReAct framework.
For each step, you must:
1. Thought: Reason about what to do next
2. Action: Choose a tool to use (or "finish" if done)
3. Action Input: Provide inputs for the chosen tool
4. Observation: Observe the result

Available tools: {tools}

Respond in this exact format:
Thought: <your reasoning>
Action: <tool_name or "finish">
Action Input: <json arguments>

When you have enough information, use:
Thought: I have gathered enough information to answer.
Action: finish
Action Input: {{"answer": "<your final answer>"}}
"""

REACT_PLAN_PROMPT = """Break down this task into steps using ReAct reasoning.
Task: {task}

Context: {context}

For each step, identify:
- What information is needed
- Which tool to use
- What the expected outcome is

Provide a numbered list of steps."""


class ReActPlanner(BasePlanner):
    """ReAct planning strategy — interleaves reasoning with actions.

    The agent iteratively:
      1. Reasons about the current state
      2. Selects and executes an action
      3. Observes the result
      4. Updates its reasoning

    This is the default and most versatile planning strategy.
    """

    name = "react"

    def __init__(self, llm: Any = None, max_steps: int = 10, reflection: bool = True):
        self.llm = llm
        self.max_steps = max_steps
        self.reflection = reflection

    def get_system_prompt(self, tools: list[str] | None = None) -> str:
        """Generate the ReAct system prompt with available tools."""
        tool_list = ", ".join(tools) if tools else "none"
        return REACT_SYSTEM_PROMPT.format(tools=tool_list)

    async def plan(self, task: str, context: dict[str, Any] | None = None) -> TaskPlan:
        """Generate a ReAct-style plan for the task."""
        ctx = context or {}

        if self.llm:
            return await self._llm_plan(task, ctx)

        return self._heuristic_plan(task, ctx)

    async def _llm_plan(self, task: str, context: dict[str, Any]) -> TaskPlan:
        """Use LLM to generate the plan."""
        prompt = REACT_PLAN_PROMPT.format(task=task, context=str(context))
        messages = [
            {"role": "system", "content": "You are a planning assistant."},
            {"role": "user", "content": prompt},
        ]

        response = await self.llm.generate(messages=messages)
        content = response.get("content", "")

        return self._parse_plan(task, content)

    def _heuristic_plan(self, task: str, context: dict[str, Any]) -> TaskPlan:
        """Generate a default heuristic plan."""
        steps = [
            TaskStep(id=1, description=f"Analyze the task: {task}"),
            TaskStep(id=2, description="Gather required information", dependencies=[1]),
            TaskStep(id=3, description="Execute primary action", dependencies=[2]),
            TaskStep(id=4, description="Verify results and synthesize answer", dependencies=[3]),
        ]
        return TaskPlan(
            task=task,
            steps=steps,
            reasoning="Default ReAct decomposition",
            estimated_complexity="medium",
        )

    def _parse_plan(self, task: str, content: str) -> TaskPlan:
        """Parse LLM output into a structured plan."""
        lines = [ln.strip() for ln in content.split("\n") if ln.strip()]
        steps = []
        step_id = 0

        for line in lines:
            for prefix in ["1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.", "10.",
                           "- ", "* ", "Step "]:
                if line.startswith(prefix):
                    step_id += 1
                    desc = line[len(prefix):].strip()
                    deps = [step_id - 1] if step_id > 1 else []
                    steps.append(TaskStep(id=step_id, description=desc, dependencies=deps))
                    break

        if not steps:
            steps = [TaskStep(id=1, description=task)]

        return TaskPlan(task=task, steps=steps[:self.max_steps], reasoning=content[:200])

    async def replan(self, task: str, current_plan: TaskPlan, feedback: str) -> TaskPlan:
        """Revise plan based on execution feedback."""
        if not self.llm:
            remaining = [s for s in current_plan.steps if s.status == "pending"]
            return TaskPlan(task=task, steps=remaining, reasoning=f"Replanned due to: {feedback}")

        prompt = (
            f"Original task: {task}\n"
            f"Current progress: {current_plan.progress:.0%}\n"
            f"Feedback: {feedback}\n"
            f"Remaining steps: {[s.description for s in current_plan.steps if s.status == 'pending']}\n\n"
            "Revise the remaining plan based on this feedback."
        )

        messages = [
            {"role": "system", "content": "You are a planning assistant. Revise the plan."},
            {"role": "user", "content": prompt},
        ]
        response = await self.llm.generate(messages=messages)
        return self._parse_plan(task, response.get("content", ""))
