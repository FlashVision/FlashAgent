"""Message and conversation types for agent communication."""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    OBSERVATION = "observation"


class ToolCall(BaseModel):
    """Represents a tool invocation request."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Represents the result of a tool execution."""

    tool_call_id: str
    name: str
    output: str
    success: bool = True
    error: str | None = None


class Message(BaseModel):
    """A single message in a conversation."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_result: ToolResult | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: float = Field(default_factory=time.time)

    @classmethod
    def system(cls, content: str) -> Message:
        return cls(role=Role.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str) -> Message:
        return cls(role=Role.USER, content=content)

    @classmethod
    def assistant(cls, content: str, tool_calls: list[ToolCall] | None = None) -> Message:
        return cls(role=Role.ASSISTANT, content=content, tool_calls=tool_calls or [])

    @classmethod
    def tool(cls, tool_call_id: str, name: str, output: str, success: bool = True) -> Message:
        return cls(
            role=Role.TOOL,
            content=output,
            tool_result=ToolResult(
                tool_call_id=tool_call_id, name=name, output=output, success=success
            ),
        )

    @classmethod
    def observation(cls, content: str) -> Message:
        return cls(role=Role.OBSERVATION, content=content)

    def to_dict(self) -> dict[str, Any]:
        """Convert to LLM-compatible dict format."""
        d: dict[str, Any] = {"role": self.role.value, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = [tc.model_dump() for tc in self.tool_calls]
        if self.tool_result:
            d["tool_call_id"] = self.tool_result.tool_call_id
        return d


class Conversation(BaseModel):
    """An ordered collection of messages forming a conversation."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    messages: list[Message] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def add(self, message: Message) -> None:
        self.messages.append(message)

    def add_user(self, content: str) -> None:
        self.add(Message.user(content))

    def add_assistant(self, content: str, tool_calls: list[ToolCall] | None = None) -> None:
        self.add(Message.assistant(content, tool_calls))

    def to_messages(self) -> list[dict[str, Any]]:
        """Convert entire conversation to LLM-compatible format."""
        return [m.to_dict() for m in self.messages]

    @property
    def last(self) -> Message | None:
        return self.messages[-1] if self.messages else None

    def truncate(self, max_messages: int) -> None:
        """Keep system messages + last N messages."""
        system_msgs = [m for m in self.messages if m.role == Role.SYSTEM]
        other_msgs = [m for m in self.messages if m.role != Role.SYSTEM]
        self.messages = system_msgs + other_msgs[-max_messages:]

    def __len__(self) -> int:
        return len(self.messages)

    def __iter__(self):
        return iter(self.messages)
