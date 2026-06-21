"""Pre-built Vision Agent — visual understanding and image analysis."""

from __future__ import annotations

from typing import Any

from flashagent.core.agent import Agent
from flashagent.memory.short_term import ShortTermMemory
from flashagent.planning.react import ReActPlanner
from flashagent.tools.vision_tools import VisionTool
from flashagent.tools.file_tools import FileReadTool

VISION_SYSTEM_PROMPT = """You are a vision agent specialized in visual understanding and image analysis.

Your capabilities:
1. Describe image contents in detail
2. Extract text from images (OCR)
3. Answer questions about visual content
4. Analyze charts, diagrams, and documents
5. Compare multiple images

Guidelines:
- Be precise and detailed in descriptions
- When extracting text, maintain formatting
- For charts/graphs, describe data trends and values
- Note spatial relationships between objects
- Indicate confidence when uncertain about visual elements"""


class VisionAgent(Agent):
    """Pre-configured agent for visual understanding and image analysis.

    Equipped with vision tools, file reading, and multimodal LLM support.
    Handles image captioning, OCR, visual QA, and document analysis.
    """

    name: str = "VisionAgent"
    description: str = "Visual understanding and image analysis specialist"
    system_prompt: str = VISION_SYSTEM_PROMPT
    max_iterations: int = 10

    def model_post_init(self, __context: Any) -> None:
        if not self.tools:
            self.tools = [
                VisionTool(llm=self.llm),
                FileReadTool(),
            ]
        if not self.memory:
            self.memory = ShortTermMemory(max_messages=20)
        if not self.planner:
            self.planner = ReActPlanner(llm=self.llm, max_steps=8)
        super().model_post_init(__context)

    async def describe_image(self, image_path: str) -> str:
        """Generate a detailed description of an image."""
        return await self.run(f"Describe the image at: {image_path}")

    async def extract_text(self, image_path: str) -> str:
        """Extract text from an image using OCR."""
        return await self.run(f"Extract all text from the image at: {image_path}")

    async def visual_qa(self, image_path: str, question: str) -> str:
        """Answer a question about an image."""
        return await self.run(f"Look at {image_path} and answer: {question}")

    async def analyze_document(self, image_path: str) -> str:
        """Analyze a document image (layout, text, structure)."""
        return await self.run(
            f"Analyze the document image at {image_path}. "
            "Extract text, describe layout, and identify key information."
        )
