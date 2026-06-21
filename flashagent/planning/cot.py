"""Chain-of-Thought (CoT) planning strategy."""

from __future__ import annotations

import logging
from typing import Any

from flashagent.planning.planner import BasePlanner, TaskPlan, TaskStep

logger = logging.getLogger(__name__)

COT_PROMPT = """Think step by step to solve this task.

Task: {task}

Context: {context}

Let's think through this carefully:
1. First, understand what is being asked.
2. Break it down into logical sub-steps.
3. Consider what information or tools are needed for each step.
4. Identify potential issues or edge cases.

Provide your step-by-step reasoning and plan."""


class ChainOfThoughtPlanner(BasePlanner):
    """Chain-of-Thought planning — explicit step-by-step reasoning.

    Prompts the LLM to decompose tasks through explicit intermediate
    reasoning steps before arriving at a plan of action.
    """

    name = "cot"

    def __init__(self, llm: Any = None, verbose: bool = True):
        self.llm = llm
        self.verbose = verbose

    async def plan(self, task: str, context: dict[str, Any] | None = None) -> TaskPlan:
        """Generate a Chain-of-Thought plan."""
        ctx = context or {}

        if self.llm:
            return await self._llm_plan(task, ctx)
        return self._default_plan(task)

    async def _llm_plan(self, task: str, context: dict[str, Any]) -> TaskPlan:
        prompt = COT_PROMPT.format(task=task, context=str(context))
        messages = [
            {"role": "system", "content": "You are an expert planner. Think step by step."},
            {"role": "user", "content": prompt},
        ]

        response = await self.llm.generate(messages=messages)
        content = response.get("content", "")

        if self.verbose:
            logger.info(f"CoT Reasoning:\n{content[:500]}")

        return self._parse_cot_response(task, content)

    def _parse_cot_response(self, task: str, content: str) -> TaskPlan:
        """Parse CoT response into structured plan."""
        lines = content.split("\n")
        steps = []
        reasoning_lines = []
        step_id = 0

        for line in lines:
            stripped = line.strip()
            is_step = False
            for prefix in ["1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.", "10."]:
                if stripped.startswith(prefix):
                    step_id += 1
                    desc = stripped[len(prefix):].strip()
                    steps.append(TaskStep(
                        id=step_id,
                        description=desc,
                        dependencies=[step_id - 1] if step_id > 1 else [],
                    ))
                    is_step = True
                    break
            if not is_step and stripped:
                reasoning_lines.append(stripped)

        if not steps:
            steps = [TaskStep(id=1, description=task)]

        return TaskPlan(
            task=task,
            steps=steps,
            reasoning="\n".join(reasoning_lines[:10]),
            estimated_complexity=self._estimate_complexity(steps),
        )

    def _default_plan(self, task: str) -> TaskPlan:
        """Generate a default CoT plan without LLM."""
        return TaskPlan(
            task=task,
            steps=[
                TaskStep(id=1, description="Understand the task requirements"),
                TaskStep(id=2, description="Identify necessary information", dependencies=[1]),
                TaskStep(id=3, description="Formulate approach", dependencies=[2]),
                TaskStep(id=4, description="Execute plan", dependencies=[3]),
                TaskStep(id=5, description="Verify and report results", dependencies=[4]),
            ],
            reasoning="Default chain-of-thought decomposition",
        )

    def _estimate_complexity(self, steps: list[TaskStep]) -> str:
        n = len(steps)
        if n <= 2:
            return "simple"
        elif n <= 5:
            return "medium"
        else:
            return "complex"

    async def replan(self, task: str, current_plan: TaskPlan, feedback: str) -> TaskPlan:
        """Revise plan with CoT reasoning about what went wrong."""
        if not self.llm:
            return self._default_plan(task)

        prompt = (
            f"Original task: {task}\n"
            f"Previous reasoning: {current_plan.reasoning}\n"
            f"Issue encountered: {feedback}\n\n"
            "Think step by step about how to adjust the plan."
        )
        messages = [
            {"role": "system", "content": "Revise the plan using chain-of-thought reasoning."},
            {"role": "user", "content": prompt},
        ]
        response = await self.llm.generate(messages=messages)
        return self._parse_cot_response(task, response.get("content", ""))
