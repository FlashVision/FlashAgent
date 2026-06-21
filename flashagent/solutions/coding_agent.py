"""Pre-built Coding Agent — code generation, review, and debugging."""

from __future__ import annotations

from typing import Any

from flashagent.core.agent import Agent
from flashagent.memory.short_term import ShortTermMemory
from flashagent.planning.react import ReActPlanner
from flashagent.tools.code_executor import CodeExecutorTool
from flashagent.tools.file_tools import FileReadTool, FileWriteTool

CODING_SYSTEM_PROMPT = """You are an expert coding agent specialized in software development.

Your capabilities:
1. Write clean, production-quality code
2. Debug issues by analyzing error messages and code flow
3. Review code for bugs, performance, and security issues
4. Refactor code for better maintainability
5. Execute code to test and validate solutions

Guidelines:
- Write well-documented, type-annotated code
- Follow language-specific best practices and idioms
- Test your solutions by executing them when possible
- Explain your reasoning when making design decisions
- Consider edge cases and error handling"""


class CodingAgent(Agent):
    """Pre-configured agent for code generation, review, and debugging.

    Equipped with code executor, file tools, ReAct planning, and memory.
    Supports Python, JavaScript, and Bash execution in a sandbox.
    """

    name: str = "CodingAgent"
    description: str = "Code generation, debugging, and review specialist"
    system_prompt: str = CODING_SYSTEM_PROMPT
    max_iterations: int = 20

    def model_post_init(self, __context: Any) -> None:
        if not self.tools:
            self.tools = [
                CodeExecutorTool(timeout=30, allowed_languages=["python", "javascript", "bash"]),
                FileReadTool(),
                FileWriteTool(),
            ]
        if not self.memory:
            self.memory = ShortTermMemory(max_messages=60)
        if not self.planner:
            self.planner = ReActPlanner(llm=self.llm, max_steps=15)
        super().model_post_init(__context)

    async def generate_code(self, specification: str, language: str = "python") -> str:
        """Generate code from a specification."""
        prompt = (
            f"Generate {language} code for the following specification:\n\n"
            f"{specification}\n\n"
            "Write clean, well-documented code. Test it if possible."
        )
        return await self.run(prompt)

    async def review_code(self, code: str, language: str = "python") -> str:
        """Review code for bugs, quality, and improvements."""
        prompt = (
            f"Review this {language} code:\n\n```{language}\n{code}\n```\n\n"
            "Check for: bugs, security issues, performance, readability, best practices."
        )
        return await self.run(prompt)

    async def debug(self, code: str, error: str, language: str = "python") -> str:
        """Debug code given an error message."""
        prompt = (
            f"Debug this {language} code:\n\n```{language}\n{code}\n```\n\n"
            f"Error: {error}\n\n"
            "Find the root cause and provide the fix."
        )
        return await self.run(prompt)
