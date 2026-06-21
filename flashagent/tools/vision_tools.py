"""Vision tools for image analysis, OCR, and visual understanding."""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any

from flashagent.tools.base import BaseTool

logger = logging.getLogger(__name__)


class VisionTool(BaseTool):
    """Analyze images using vision-language models.

    Supports image captioning, OCR, visual QA, and object description
    via multimodal LLMs (GPT-4o, LLaVA, etc.).
    """

    name = "vision_tools"
    description = "Analyze an image: describe contents, extract text (OCR), or answer questions about it."
    parameters = {
        "image_path": {"type": "string", "description": "Path to the image file", "required": True},
        "question": {"type": "string", "description": "Question about the image (optional)", "required": False},
        "task": {"type": "string", "description": "Task: 'describe', 'ocr', 'qa'", "required": False},
    }

    SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff"}

    def __init__(self, llm: Any = None, ocr_backend: str = "llm"):
        self.llm = llm
        self.ocr_backend = ocr_backend

    async def execute(self, image_path: str, question: str = "",
                      task: str = "describe", **kwargs: Any) -> str:
        path = Path(image_path)

        if not path.exists():
            return f"Error: Image not found: {image_path}"
        if path.suffix.lower() not in self.SUPPORTED_FORMATS:
            return f"Error: Unsupported format '{path.suffix}'. Supported: {self.SUPPORTED_FORMATS}"

        if task == "ocr":
            return await self._ocr(path)
        elif task == "qa" and question:
            return await self._visual_qa(path, question)
        else:
            return await self._describe(path)

    async def _describe(self, path: Path) -> str:
        """Generate a detailed description of the image."""
        if self.llm is None:
            return self._fallback_describe(path)

        image_data = self._encode_image(path)
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image in detail."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}},
            ],
        }]

        response = await self.llm.generate(messages=messages)
        return response.get("content", "Unable to describe image.")

    async def _ocr(self, path: Path) -> str:
        """Extract text from image."""
        if self.llm is None:
            return self._fallback_ocr(path)

        image_data = self._encode_image(path)
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Extract all text visible in this image. Return only the extracted text."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}},
            ],
        }]

        response = await self.llm.generate(messages=messages)
        return response.get("content", "No text detected.")

    async def _visual_qa(self, path: Path, question: str) -> str:
        """Answer a question about the image."""
        if self.llm is None:
            return "Error: No LLM configured for visual QA."

        image_data = self._encode_image(path)
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}},
            ],
        }]

        response = await self.llm.generate(messages=messages)
        return response.get("content", "Unable to answer.")

    def _encode_image(self, path: Path) -> str:
        """Encode image to base64."""
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _fallback_describe(self, path: Path) -> str:
        """Basic image info without an LLM."""
        try:
            from PIL import Image
            img = Image.open(path)
            return (
                f"Image: {path.name}\n"
                f"Size: {img.size[0]}x{img.size[1]}\n"
                f"Format: {img.format}\n"
                f"Mode: {img.mode}"
            )
        except ImportError:
            stat = path.stat()
            return f"Image: {path.name} ({stat.st_size} bytes)"

    def _fallback_ocr(self, path: Path) -> str:
        """Attempt OCR without LLM using pytesseract if available."""
        try:
            import pytesseract
            from PIL import Image
            img = Image.open(path)
            return pytesseract.image_to_string(img)
        except ImportError:
            return "Error: No OCR backend available. Install pytesseract or configure an LLM."
