"""Base Agent class — the fundamental building block of FlashAgent."""

from __future__ import annotations

import logging
from dataclasses import field
from typing import Any

from pydantic import BaseModel, Field

from flashagent.core.loop import AgentLoop
from flashagent.core.message import Conversation, Message, Role, ToolCall
from flashagent.core.state import AgentState, StateManager

logger = logging.getLogger(__name__)


class LLMResponse(BaseModel):
    """Structured response from the LLM."""

    content: str = ""
    thought: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    is_final_answer: bool = False
    raw: dict[str, Any] = Field(default_factory=dict)


class Agent(BaseModel):
    """Production-grade AI agent with observe-think-act capabilities.

    Supports tool-calling, memory management, planning strategies,
    and multi-agent orchestration via delegation.
    """

    name: str = "FlashAgent"
    description: str = "A general-purpose AI agent"
    system_prompt: str = Field(default="You are a helpful AI assistant.")
    max_iterations: int = 20
    verbose: bool = True

    # Components (set after init)
    llm: Any = None
    tools: list[Any] = Field(default_factory=list)
    memory: Any = None
    planner: Any = None

    # Internal state
    conversation: Conversation = Field(default_factory=Conversation)
    _state_manager: StateManager | None = None
    _loop: AgentLoop | None = None

    model_config = {"arbitrary_types_allowed": True}

    def model_post_init(self, __context: Any) -> None:
        self.conversation.add(Message.system(self.system_prompt))
        self._state_manager = StateManager(max_steps=self.max_iterations)

    @property
    def state(self) -> AgentState:
        assert self._state_manager is not None
        return self._state_manager.state

    @property
    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools]

    def get_tool(self, name: str) -> Any | None:
        for tool in self.tools:
            if tool.name == name:
                return tool
        return None

    def _build_tool_descriptions(self) -> str:
        """Generate tool descriptions for the system prompt."""
        if not self.tools:
            return ""
        lines = ["Available tools:"]
        for tool in self.tools:
            params = ", ".join(
                f"{k}: {v}" for k, v in getattr(tool, "parameters", {}).items()
            )
            lines.append(f"  - {tool.name}: {tool.description}")
            if params:
                lines.append(f"    Parameters: {params}")
        return "\n".join(lines)

    async def think(self) -> LLMResponse:
        """Query the LLM for the next reasoning step."""
        if self.llm is None:
            raise RuntimeError("No LLM configured for this agent.")

        messages = self.conversation.to_messages()
        tool_schemas = [t.to_schema() for t in self.tools] if self.tools else None

        raw_response = await self.llm.generate(messages=messages, tools=tool_schemas)

        return self._parse_llm_response(raw_response)

    def _parse_llm_response(self, raw: dict[str, Any]) -> LLMResponse:
        """Parse raw LLM output into structured response."""
        content = raw.get("content", "")
        thought = raw.get("thought", "")
        tool_calls_raw = raw.get("tool_calls", [])

        tool_calls = []
        for tc in tool_calls_raw:
            tool_calls.append(ToolCall(
                id=tc.get("id", ""),
                name=tc.get("name", tc.get("function", {}).get("name", "")),
                arguments=tc.get("arguments", tc.get("function", {}).get("arguments", {})),
            ))

        is_final = not tool_calls and content and "FINAL ANSWER" in raw.get("_raw", "")
        if not tool_calls and content:
            is_final = True

        return LLMResponse(
            content=content,
            thought=thought,
            tool_calls=tool_calls,
            is_final_answer=is_final,
            raw=raw,
        )

    async def act(self, tool_call: ToolCall) -> str:
        """Execute a tool call and return the observation."""
        tool = self.get_tool(tool_call.name)
        if tool is None:
            return f"Error: Tool '{tool_call.name}' not found. Available: {self.tool_names}"

        try:
            result = await tool.execute(**tool_call.arguments)
            return str(result)
        except Exception as e:
            logger.error(f"Tool execution error: {e}")
            return f"Error executing {tool_call.name}: {e}"

    def observe(self, tool_call: ToolCall, observation: str) -> None:
        """Feed tool result back into conversation."""
        self.conversation.add(Message.assistant(
            content="",
            tool_calls=[tool_call],
        ))
        self.conversation.add(Message.tool(
            tool_call_id=tool_call.id,
            name=tool_call.name,
            output=observation,
        ))

        if self.memory:
            self.memory.add(f"Tool {tool_call.name}: {observation[:500]}")

    async def run(self, task: str) -> str:
        """Execute the full agent loop for a given task."""
        loop = AgentLoop(agent=self, max_iterations=self.max_iterations, verbose=self.verbose)
        return await loop.run(task)

    async def chat(self, message: str) -> str:
        """Single-turn chat without full agent loop (no tools)."""
        self.conversation.add_user(message)

        if self.llm is None:
            raise RuntimeError("No LLM configured for this agent.")

        messages = self.conversation.to_messages()
        response = await self.llm.generate(messages=messages)
        content = response.get("content", "")

        self.conversation.add_assistant(content)
        return content

    def reset(self) -> None:
        """Reset the agent state and conversation."""
        self.conversation = Conversation()
        self.conversation.add(Message.system(self.system_prompt))
        if self._state_manager:
            self._state_manager.reset()

    def __repr__(self) -> str:
        return f"Agent(name={self.name!r}, tools={self.tool_names})"
