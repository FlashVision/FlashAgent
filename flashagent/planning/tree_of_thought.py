"""Tree-of-Thought (ToT) planning strategy with branching search."""

from __future__ import annotations

import logging
from typing import Any

from flashagent.planning.planner import BasePlanner, TaskPlan, TaskStep

logger = logging.getLogger(__name__)

TOT_GENERATION_PROMPT = """Generate {n_branches} different approaches to solve this task.
Task: {task}
Context: {context}

For each approach, provide:
- A brief description of the strategy
- Key steps involved
- Potential advantages and risks

Format as:
Approach 1: ...
Steps: ...
Pros: ...
Cons: ...
"""

TOT_EVALUATION_PROMPT = """Evaluate these approaches for solving: {task}

{approaches}

Rate each approach on a scale of 1-10 considering:
- Likelihood of success
- Efficiency (fewer steps = better)
- Robustness to errors

Select the best approach and explain why."""


class ThoughtNode:
    """A node in the thought tree."""

    def __init__(self, content: str, score: float = 0.0, parent: ThoughtNode | None = None):
        self.content = content
        self.score = score
        self.parent = parent
        self.children: list[ThoughtNode] = []
        self.depth: int = (parent.depth + 1) if parent else 0

    def add_child(self, content: str, score: float = 0.0) -> ThoughtNode:
        child = ThoughtNode(content=content, score=score, parent=self)
        self.children.append(child)
        return child

    def get_path(self) -> list[str]:
        """Get the path from root to this node."""
        path = []
        node: ThoughtNode | None = self
        while node:
            path.append(node.content)
            node = node.parent
        return list(reversed(path))

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


class TreeOfThoughtPlanner(BasePlanner):
    """Tree-of-Thought planning — explores multiple reasoning paths.

    Generates branching thought paths, evaluates each branch,
    and selects the most promising approach. Effective for complex
    tasks with multiple valid solution strategies.
    """

    name = "tree_of_thought"

    def __init__(self, llm: Any = None, n_branches: int = 3,
                 max_depth: int = 3, beam_width: int = 2):
        self.llm = llm
        self.n_branches = n_branches
        self.max_depth = max_depth
        self.beam_width = beam_width

    async def plan(self, task: str, context: dict[str, Any] | None = None) -> TaskPlan:
        """Generate plan by exploring a tree of thought paths."""
        ctx = context or {}

        if self.llm:
            return await self._tot_plan(task, ctx)
        return self._default_plan(task)

    async def _tot_plan(self, task: str, context: dict[str, Any]) -> TaskPlan:
        """Full ToT planning with generation and evaluation."""
        root = ThoughtNode(content=task)

        # Generate initial branches
        branches = await self._generate_branches(task, context)

        for branch_content in branches:
            root.add_child(branch_content)

        # Evaluate and select best branch
        best_branch = await self._evaluate_branches(task, root.children)

        # Convert best branch to plan
        return self._branch_to_plan(task, best_branch)

    async def _generate_branches(self, task: str, context: dict[str, Any]) -> list[str]:
        """Generate multiple approach branches."""
        prompt = TOT_GENERATION_PROMPT.format(
            n_branches=self.n_branches, task=task, context=str(context)
        )
        messages = [
            {"role": "system", "content": "Generate diverse approaches to solve the task."},
            {"role": "user", "content": prompt},
        ]

        response = await self.llm.generate(messages=messages)
        content = response.get("content", "")

        branches = []
        current_branch = []
        for line in content.split("\n"):
            if line.strip().startswith("Approach") and current_branch:
                branches.append("\n".join(current_branch))
                current_branch = [line]
            else:
                current_branch.append(line)
        if current_branch:
            branches.append("\n".join(current_branch))

        return branches[:self.n_branches] if branches else [task]

    async def _evaluate_branches(self, task: str,
                                 nodes: list[ThoughtNode]) -> ThoughtNode:
        """Evaluate thought branches and return the best one."""
        if not nodes:
            return ThoughtNode(content=task)

        approaches = "\n\n".join(
            f"Approach {i+1}:\n{node.content}" for i, node in enumerate(nodes)
        )
        prompt = TOT_EVALUATION_PROMPT.format(task=task, approaches=approaches)
        messages = [
            {"role": "system", "content": "Evaluate the approaches objectively."},
            {"role": "user", "content": prompt},
        ]

        response = await self.llm.generate(messages=messages)
        content = response.get("content", "").lower()

        # Simple heuristic: find which approach number is mentioned most positively
        best_idx = 0
        for i in range(len(nodes)):
            if f"approach {i+1}" in content and ("best" in content or "recommend" in content):
                best_idx = i
                break

        nodes[best_idx].score = 1.0
        return nodes[best_idx]

    def _branch_to_plan(self, task: str, node: ThoughtNode) -> TaskPlan:
        """Convert a thought branch into an actionable plan."""
        lines = [ln.strip() for ln in node.content.split("\n") if ln.strip()]
        steps = []
        step_id = 0

        for line in lines:
            for prefix in ["1.", "2.", "3.", "4.", "5.", "- ", "* ", "Step "]:
                if line.startswith(prefix):
                    step_id += 1
                    desc = line[len(prefix):].strip()
                    steps.append(TaskStep(
                        id=step_id,
                        description=desc,
                        dependencies=[step_id - 1] if step_id > 1 else [],
                    ))
                    break

        if not steps:
            steps = [
                TaskStep(id=1, description="Analyze task using selected approach"),
                TaskStep(id=2, description="Execute primary strategy", dependencies=[1]),
                TaskStep(id=3, description="Verify and refine results", dependencies=[2]),
            ]

        return TaskPlan(
            task=task,
            steps=steps,
            reasoning=f"Selected via Tree-of-Thought from {self.n_branches} branches:\n{node.content[:300]}",
        )

    def _default_plan(self, task: str) -> TaskPlan:
        """Default plan without LLM."""
        return TaskPlan(
            task=task,
            steps=[
                TaskStep(id=1, description="Explore solution approaches"),
                TaskStep(id=2, description="Select most promising path", dependencies=[1]),
                TaskStep(id=3, description="Execute chosen approach", dependencies=[2]),
                TaskStep(id=4, description="Validate results", dependencies=[3]),
            ],
            reasoning="Default tree-of-thought structure",
        )

    async def replan(self, task: str, current_plan: TaskPlan, feedback: str) -> TaskPlan:
        """Replan by generating new branches excluding failed approaches."""
        context = {"failed_approach": current_plan.reasoning, "feedback": feedback}
        return await self.plan(task, context)
