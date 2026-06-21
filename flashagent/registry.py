"""Global registry for agents, tools, planners, memory stores, and LLM providers."""

from __future__ import annotations

import logging
from typing import Any, Type

logger = logging.getLogger(__name__)


class Registry:
    """Central registry for all FlashAgent components.

    Provides a unified interface to register and retrieve:
      - Agents
      - Tools
      - Planners
      - Memory stores
      - LLM providers
    """

    AGENTS: dict[str, Type[Any]] = {}
    TOOLS: dict[str, Type[Any]] = {}
    PLANNERS: dict[str, Type[Any]] = {}
    MEMORY_STORES: dict[str, Type[Any]] = {}
    LLM_PROVIDERS: dict[str, Type[Any]] = {}

    @classmethod
    def register_agent(cls, name: str | None = None):
        """Decorator to register an agent class."""
        def decorator(agent_cls: Type[Any]) -> Type[Any]:
            key = name or agent_cls.__name__
            cls.AGENTS[key] = agent_cls
            logger.debug(f"Registered agent: {key}")
            return agent_cls
        return decorator

    @classmethod
    def register_tool(cls, name: str | None = None):
        """Decorator to register a tool class."""
        def decorator(tool_cls: Type[Any]) -> Type[Any]:
            key = name or getattr(tool_cls, "name", tool_cls.__name__)
            cls.TOOLS[key] = tool_cls
            logger.debug(f"Registered tool: {key}")
            return tool_cls
        return decorator

    @classmethod
    def register_planner(cls, name: str | None = None):
        """Decorator to register a planner class."""
        def decorator(planner_cls: Type[Any]) -> Type[Any]:
            key = name or getattr(planner_cls, "name", planner_cls.__name__)
            cls.PLANNERS[key] = planner_cls
            logger.debug(f"Registered planner: {key}")
            return planner_cls
        return decorator

    @classmethod
    def register_memory(cls, name: str | None = None):
        """Decorator to register a memory store class."""
        def decorator(memory_cls: Type[Any]) -> Type[Any]:
            key = name or memory_cls.__name__
            cls.MEMORY_STORES[key] = memory_cls
            logger.debug(f"Registered memory store: {key}")
            return memory_cls
        return decorator

    @classmethod
    def register_llm(cls, name: str | None = None):
        """Decorator to register an LLM provider class."""
        def decorator(llm_cls: Type[Any]) -> Type[Any]:
            key = name or llm_cls.__name__
            cls.LLM_PROVIDERS[key] = llm_cls
            logger.debug(f"Registered LLM provider: {key}")
            return llm_cls
        return decorator

    @classmethod
    def get_agent(cls, name: str) -> Type[Any]:
        if name not in cls.AGENTS:
            raise KeyError(f"Agent '{name}' not registered. Available: {list(cls.AGENTS.keys())}")
        return cls.AGENTS[name]

    @classmethod
    def get_tool(cls, name: str) -> Type[Any]:
        if name not in cls.TOOLS:
            raise KeyError(f"Tool '{name}' not registered. Available: {list(cls.TOOLS.keys())}")
        return cls.TOOLS[name]

    @classmethod
    def get_planner(cls, name: str) -> Type[Any]:
        if name not in cls.PLANNERS:
            raise KeyError(f"Planner '{name}' not registered. Available: {list(cls.PLANNERS.keys())}")
        return cls.PLANNERS[name]

    @classmethod
    def get_memory(cls, name: str) -> Type[Any]:
        if name not in cls.MEMORY_STORES:
            raise KeyError(f"Memory store '{name}' not registered. Available: {list(cls.MEMORY_STORES.keys())}")
        return cls.MEMORY_STORES[name]

    @classmethod
    def get_llm(cls, name: str) -> Type[Any]:
        if name not in cls.LLM_PROVIDERS:
            raise KeyError(f"LLM provider '{name}' not registered. Available: {list(cls.LLM_PROVIDERS.keys())}")
        return cls.LLM_PROVIDERS[name]

    @classmethod
    def list_all(cls) -> dict[str, list[str]]:
        """List all registered components."""
        return {
            "agents": list(cls.AGENTS.keys()),
            "tools": list(cls.TOOLS.keys()),
            "planners": list(cls.PLANNERS.keys()),
            "memory_stores": list(cls.MEMORY_STORES.keys()),
            "llm_providers": list(cls.LLM_PROVIDERS.keys()),
        }

    @classmethod
    def _register_defaults(cls) -> None:
        """Register built-in components."""
        from flashagent.core.agent import Agent
        from flashagent.tools.web_search import WebSearchTool
        from flashagent.tools.code_executor import CodeExecutorTool
        from flashagent.tools.file_tools import FileReadTool, FileWriteTool
        from flashagent.tools.vision_tools import VisionTool
        from flashagent.tools.calculator import CalculatorTool
        from flashagent.tools.browser import BrowserTool
        from flashagent.planning.react import ReActPlanner
        from flashagent.planning.cot import ChainOfThoughtPlanner
        from flashagent.planning.tree_of_thought import TreeOfThoughtPlanner
        from flashagent.memory.short_term import ShortTermMemory
        from flashagent.memory.long_term import LongTermMemory
        from flashagent.memory.episodic import EpisodicMemory
        from flashagent.llm.openai_llm import OpenAILLM
        from flashagent.llm.hf_llm import HuggingFaceLLM
        from flashagent.solutions.research_agent import ResearchAgent
        from flashagent.solutions.coding_agent import CodingAgent
        from flashagent.solutions.vision_agent import VisionAgent

        cls.AGENTS.update({
            "Agent": Agent,
            "ResearchAgent": ResearchAgent,
            "CodingAgent": CodingAgent,
            "VisionAgent": VisionAgent,
        })
        cls.TOOLS.update({
            "web_search": WebSearchTool,
            "code_executor": CodeExecutorTool,
            "file_read": FileReadTool,
            "file_write": FileWriteTool,
            "vision_tools": VisionTool,
            "calculator": CalculatorTool,
            "browser": BrowserTool,
        })
        cls.PLANNERS.update({
            "react": ReActPlanner,
            "cot": ChainOfThoughtPlanner,
            "tree_of_thought": TreeOfThoughtPlanner,
        })
        cls.MEMORY_STORES.update({
            "short_term": ShortTermMemory,
            "long_term": LongTermMemory,
            "episodic": EpisodicMemory,
        })
        cls.LLM_PROVIDERS.update({
            "openai": OpenAILLM,
            "huggingface": HuggingFaceLLM,
        })
