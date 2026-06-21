"""Logging configuration for FlashAgent."""

from __future__ import annotations

import logging
import sys
from typing import Any


def setup_logging(level: str = "INFO", log_file: str | None = None,
                  format_style: str = "rich") -> None:
    """Configure logging for the FlashAgent framework.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR).
        log_file: Optional file path for log output.
        format_style: 'rich' for colored terminal output, 'plain' for simple format.
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    if format_style == "rich":
        fmt = "%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s"
        datefmt = "%H:%M:%S"
    else:
        fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        datefmt = "%Y-%m-%d %H:%M:%S"

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if log_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=log_level,
        format=fmt,
        datefmt=datefmt,
        handlers=handlers,
        force=True,
    )

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Get a named logger for a module."""
    return logging.getLogger(f"flashagent.{name}")
