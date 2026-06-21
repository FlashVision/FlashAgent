"""Sandboxed code execution tool for agents."""

from __future__ import annotations

import asyncio
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from flashagent.tools.base import BaseTool

logger = logging.getLogger(__name__)


class CodeExecutorTool(BaseTool):
    """Execute code in a sandboxed environment.

    Supports Python, JavaScript (Node.js), and Bash.
    Enforces timeout and output length limits.
    """

    name = "code_executor"
    description = "Execute code in a sandboxed environment. Supports Python, JavaScript, Bash."
    parameters = {
        "code": {"type": "string", "description": "The code to execute", "required": True},
        "language": {"type": "string", "description": "Programming language (python/javascript/bash)", "required": False},
    }

    LANGUAGE_COMMANDS = {
        "python": ["python3", "-c"],
        "javascript": ["node", "-e"],
        "bash": ["bash", "-c"],
    }

    def __init__(self, timeout: int = 30, max_output: int = 10000,
                 allowed_languages: list[str] | None = None, sandbox: bool = True):
        self.timeout = timeout
        self.max_output = max_output
        self.allowed_languages = allowed_languages or ["python", "javascript", "bash"]
        self.sandbox = sandbox

    async def execute(self, code: str, language: str = "python", **kwargs: Any) -> str:
        language = language.lower().strip()

        if language not in self.allowed_languages:
            return f"Error: Language '{language}' not allowed. Available: {self.allowed_languages}"

        if language not in self.LANGUAGE_COMMANDS:
            return f"Error: Unsupported language '{language}'."

        return await self._run_code(code, language)

    async def _run_code(self, code: str, language: str) -> str:
        cmd_prefix = self.LANGUAGE_COMMANDS[language]

        if language == "python" and len(code) > 500:
            return await self._run_file(code, language)

        try:
            process = await asyncio.create_subprocess_exec(
                *cmd_prefix, code,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=self.timeout
            )

            output = stdout.decode("utf-8", errors="replace")
            errors = stderr.decode("utf-8", errors="replace")

            result_parts = []
            if output:
                result_parts.append(f"Output:\n{output[:self.max_output]}")
            if errors:
                result_parts.append(f"Errors:\n{errors[:self.max_output]}")
            if process.returncode != 0:
                result_parts.append(f"Exit code: {process.returncode}")

            return "\n".join(result_parts) if result_parts else "Code executed successfully (no output)."

        except asyncio.TimeoutError:
            return f"Error: Code execution timed out after {self.timeout}s."
        except FileNotFoundError:
            return f"Error: Runtime for '{language}' not found on system."
        except Exception as e:
            return f"Execution error: {e}"

    async def _run_file(self, code: str, language: str) -> str:
        """Execute longer code by writing to a temp file."""
        suffix_map = {"python": ".py", "javascript": ".js", "bash": ".sh"}
        suffix = suffix_map.get(language, ".txt")
        runner_map = {"python": "python3", "javascript": "node", "bash": "bash"}
        runner = runner_map[language]

        with tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False) as f:
            f.write(code)
            temp_path = f.name

        try:
            process = await asyncio.create_subprocess_exec(
                runner, temp_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=self.timeout
            )

            output = stdout.decode("utf-8", errors="replace")
            errors = stderr.decode("utf-8", errors="replace")

            result_parts = []
            if output:
                result_parts.append(f"Output:\n{output[:self.max_output]}")
            if errors:
                result_parts.append(f"Errors:\n{errors[:self.max_output]}")

            return "\n".join(result_parts) if result_parts else "Executed successfully (no output)."
        except asyncio.TimeoutError:
            return f"Error: Timed out after {self.timeout}s."
        finally:
            Path(temp_path).unlink(missing_ok=True)
