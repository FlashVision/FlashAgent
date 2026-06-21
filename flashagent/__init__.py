"""FlashAgent — Production-grade Agentic AI Framework.

Multi-agent orchestration, tool-calling, memory, and planning for LLM-powered agents.
"""

__version__ = "1.0.0"
__author__ = "Gaurav14cs17"

from flashagent.core.agent import Agent
from flashagent.tools.base import BaseTool, Tool
from flashagent.memory.short_term import ShortTermMemory
from flashagent.memory.long_term import LongTermMemory
from flashagent.orchestration.crew import Crew
from flashagent.planning.react import ReActPlanner
from flashagent.planning.cot import ChainOfThoughtPlanner
from flashagent.planning.tree_of_thought import TreeOfThoughtPlanner
from flashagent.solutions.coding_agent import CodingAgent
from flashagent.solutions.vision_agent import VisionAgent
from flashagent.solutions.research_agent import ResearchAgent
from flashagent.analytics.benchmark import Benchmark
from flashagent.registry import Registry

# Convenience aliases
Memory = ShortTermMemory

__all__ = [
    "Agent",
    "Tool",
    "BaseTool",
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
    "Registry",
]
