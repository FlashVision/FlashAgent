"""File system tools for reading and writing files."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from flashagent.tools.base import BaseTool

logger = logging.getLogger(__name__)


class FileReadTool(BaseTool):
    """Read the contents of a file."""

    name = "file_read"
    description = "Read the contents of a file given its path."
    parameters = {
        "path": {"type": "string", "description": "Path to the file to read", "required": True},
        "encoding": {"type": "string", "description": "File encoding (default: utf-8)", "required": False},
    }

    def __init__(self, base_dir: str | None = None, max_size: int = 100_000):
        self.base_dir = Path(base_dir) if base_dir else None
        self.max_size = max_size

    async def execute(self, path: str, encoding: str = "utf-8", **kwargs: Any) -> str:
        file_path = self._resolve_path(path)

        if not file_path.exists():
            return f"Error: File not found: {file_path}"
        if not file_path.is_file():
            return f"Error: Not a file: {file_path}"

        try:
            content = file_path.read_text(encoding=encoding)
            if len(content) > self.max_size:
                content = content[:self.max_size] + f"\n\n[Truncated at {self.max_size} chars]"
            return content
        except Exception as e:
            return f"Error reading file: {e}"

    def _resolve_path(self, path: str) -> Path:
        p = Path(path)
        if self.base_dir and not p.is_absolute():
            return self.base_dir / p
        return p


class FileWriteTool(BaseTool):
    """Write content to a file."""

    name = "file_write"
    description = "Write content to a file. Creates parent directories if needed."
    parameters = {
        "path": {"type": "string", "description": "Path to write to", "required": True},
        "content": {"type": "string", "description": "Content to write", "required": True},
        "mode": {"type": "string", "description": "Write mode: 'w' (overwrite) or 'a' (append)", "required": False},
    }

    def __init__(self, base_dir: str | None = None, allowed_extensions: list[str] | None = None):
        self.base_dir = Path(base_dir) if base_dir else None
        self.allowed_extensions = allowed_extensions

    async def execute(self, path: str, content: str, mode: str = "w", **kwargs: Any) -> str:
        file_path = self._resolve_path(path)

        if self.allowed_extensions:
            if file_path.suffix not in self.allowed_extensions:
                return f"Error: Extension '{file_path.suffix}' not allowed."

        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            with open(file_path, mode, encoding="utf-8") as f:
                f.write(content)
            return f"Successfully wrote {len(content)} characters to {file_path}"
        except Exception as e:
            return f"Error writing file: {e}"

    def _resolve_path(self, path: str) -> Path:
        p = Path(path)
        if self.base_dir and not p.is_absolute():
            return self.base_dir / p
        return p
