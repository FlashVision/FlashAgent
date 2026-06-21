"""Pre-built Research Agent — web research and fact-finding."""

from __future__ import annotations

from typing import Any

from flashagent.core.agent import Agent
from flashagent.memory.short_term import ShortTermMemory
from flashagent.planning.react import ReActPlanner
from flashagent.tools.web_search import WebSearchTool

RESEARCH_SYSTEM_PROMPT = """You are a research agent specialized in finding accurate, up-to-date information.

Your approach:
1. Decompose the research question into sub-queries
2. Search for information from multiple angles
3. Cross-reference findings for accuracy
4. Synthesize a comprehensive, well-sourced answer

Always cite sources when possible. If information is uncertain, indicate confidence level.
Be thorough but concise. Focus on facts over opinions."""


class ResearchAgent(Agent):
    """Pre-configured agent for web research and fact-finding.

    Equipped with web search, ReAct planning, and short-term memory.
    Ideal for information gathering, fact-checking, and report generation.
    """

    name: str = "ResearchAgent"
    description: str = "Web research and fact-finding specialist"
    system_prompt: str = RESEARCH_SYSTEM_PROMPT
    max_iterations: int = 15

    def model_post_init(self, __context: Any) -> None:
        if not self.tools:
            self.tools = [WebSearchTool()]
        if not self.memory:
            self.memory = ShortTermMemory(max_messages=40)
        if not self.planner:
            self.planner = ReActPlanner(llm=self.llm)
        super().model_post_init(__context)

    async def research(self, topic: str, depth: str = "standard") -> str:
        """Perform focused research on a topic.

        Args:
            topic: The research question or topic.
            depth: "quick" (1-2 searches), "standard" (3-5), or "deep" (5-10).
        """
        max_iter_map = {"quick": 5, "standard": 10, "deep": 20}
        self.max_iterations = max_iter_map.get(depth, 10)

        prompt = (
            f"Research the following topic thoroughly: {topic}\n\n"
            "Provide a well-structured answer with key findings."
        )
        return await self.run(prompt)
