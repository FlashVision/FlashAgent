"""FlashAgent — Production-grade Agentic AI Framework.

Multi-agent orchestration, tool-calling, memory, and planning for LLM-powered agents.
"""

__version__ = "1.0.0"
__author__ = "Gaurav14cs17"

from flashagent.analytics.benchmark import Benchmark
from flashagent.analytics.cost_tracker import CostTracker
from flashagent.core.agent import Agent
from flashagent.llm.structured import StructuredOutputHandler
from flashagent.memory.long_term import LongTermMemory
from flashagent.memory.short_term import ShortTermMemory
from flashagent.orchestration.crew import Crew
from flashagent.planning.cot import ChainOfThoughtPlanner
from flashagent.planning.react import ReActPlanner
from flashagent.planning.tree_of_thought import TreeOfThoughtPlanner
from flashagent.protocols.mcp import MCPClient, MCPTool
from flashagent.registry import Registry
from flashagent.safety.guardrails import GuardrailsEngine
from flashagent.serving.api import AgentServer, create_app
from flashagent.solutions.coding_agent import CodingAgent
from flashagent.solutions.research_agent import ResearchAgent
from flashagent.solutions.vision_agent import VisionAgent
from flashagent.tools.base import BaseTool, Tool
from flashagent.tools.browser import BrowserTool

# Convenience aliases
Memory = ShortTermMemory

__all__ = [
    "Agent",
    "Tool",
    "BaseTool",
    "BrowserTool",
    "Memory",
    "ShortTermMemory",
    "LongTermMemory",
    "Crew",
    "ReActPlanner",
    "ChainOfThoughtPlanner",
    "TreeOfThoughtPlanner",
    "CodingAgent",
    "VisionAgent",
    "ResearchAgent",
    "Benchmark",
    "CostTracker",
    "Registry",
    "MCPClient",
    "MCPTool",
    "StructuredOutputHandler",
    "GuardrailsEngine",
    "AgentServer",
    "create_app",
]
