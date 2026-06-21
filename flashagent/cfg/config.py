"""Configuration management for FlashAgent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from flashagent.utils.io import load_yaml


class LLMConfig(BaseModel):
    provider: str = "openai"
    model: str = "gpt-4o"
    temperature: float = 0.7
    max_tokens: int = 4096
    timeout: float = 60.0


class PlanningConfig(BaseModel):
    strategy: str = "react"
    max_steps: int = 10
    reflection: bool = True


class MemoryConfig(BaseModel):
    short_term: dict[str, Any] = Field(default_factory=lambda: {"max_messages": 50})
    long_term: dict[str, Any] = Field(default_factory=lambda: {"enabled": False})
    episodic: dict[str, Any] = Field(default_factory=lambda: {"enabled": False})


class AgentConfig(BaseModel):
    name: str = "FlashAgent"
    description: str = "A general-purpose AI agent"
    max_iterations: int = 20
    verbose: bool = True


class FlashAgentConfig(BaseModel):
    """Root configuration object for FlashAgent."""

    agent: AgentConfig = Field(default_factory=AgentConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    planning: PlanningConfig = Field(default_factory=PlanningConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    tools: list[str] = Field(default_factory=list)
    callbacks: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> FlashAgentConfig:
        """Load configuration from a YAML file."""
        data = load_yaml(path)
        return cls(**data)


def load_config(path: str | Path) -> FlashAgentConfig:
    """Load and validate a FlashAgent configuration file."""
    return FlashAgentConfig.from_yaml(path)
