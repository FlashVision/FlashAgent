"""Tests for the Registry class."""

import pytest

from flashagent.registry import Registry
from flashagent.core.agent import Agent
from flashagent.tools.calculator import CalculatorTool


class TestRegistry:
    def setup_method(self):
        Registry.AGENTS.clear()
        Registry.TOOLS.clear()
        Registry.PLANNERS.clear()
        Registry.MEMORY_STORES.clear()
        Registry.LLM_PROVIDERS.clear()

    def test_register_defaults(self):
        Registry._register_defaults()
        assert "Agent" in Registry.AGENTS
        assert "calculator" in Registry.TOOLS
        assert "react" in Registry.PLANNERS
        assert "short_term" in Registry.MEMORY_STORES
        assert "openai" in Registry.LLM_PROVIDERS

    def test_register_agent_decorator(self):
        @Registry.register_agent("custom_agent")
        class CustomAgent:
            pass

        assert "custom_agent" in Registry.AGENTS
        assert Registry.get_agent("custom_agent") is CustomAgent

    def test_register_tool_decorator(self):
        @Registry.register_tool("my_tool")
        class MyTool:
            name = "my_tool"

        assert "my_tool" in Registry.TOOLS

    def test_get_nonexistent_raises(self):
        with pytest.raises(KeyError):
            Registry.get_agent("nonexistent")

    def test_list_all(self):
        Registry._register_defaults()
        all_components = Registry.list_all()
        assert "agents" in all_components
        assert "tools" in all_components
        assert "planners" in all_components
        assert len(all_components["agents"]) > 0

    def test_register_planner(self):
        @Registry.register_planner("my_planner")
        class MyPlanner:
            name = "my_planner"

        assert "my_planner" in Registry.PLANNERS
        assert Registry.get_planner("my_planner") is MyPlanner

    def test_register_memory(self):
        @Registry.register_memory("my_memory")
        class MyMemory:
            pass

        assert "my_memory" in Registry.MEMORY_STORES

    def test_register_llm(self):
        @Registry.register_llm("my_llm")
        class MyLLM:
            pass

        assert "my_llm" in Registry.LLM_PROVIDERS
