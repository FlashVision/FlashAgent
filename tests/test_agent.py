"""Tests for the core Agent class."""

import pytest
import asyncio

from flashagent.core.agent import Agent, LLMResponse
from flashagent.core.message import Message, Conversation, Role, ToolCall
from flashagent.core.state import AgentState, AgentStatus, StateManager
from flashagent.tools.calculator import CalculatorTool


class TestMessage:
    def test_create_user_message(self):
        msg = Message.user("Hello")
        assert msg.role == Role.USER
        assert msg.content == "Hello"
        assert msg.id

    def test_create_system_message(self):
        msg = Message.system("You are helpful.")
        assert msg.role == Role.SYSTEM

    def test_create_assistant_message_with_tool_calls(self):
        tc = ToolCall(name="calculator", arguments={"expression": "2+2"})
        msg = Message.assistant("Let me calculate.", tool_calls=[tc])
        assert msg.role == Role.ASSISTANT
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0].name == "calculator"

    def test_message_to_dict(self):
        msg = Message.user("Test")
        d = msg.to_dict()
        assert d["role"] == "user"
        assert d["content"] == "Test"


class TestConversation:
    def test_add_messages(self):
        conv = Conversation()
        conv.add_user("Hi")
        conv.add_assistant("Hello!")
        assert len(conv) == 2

    def test_truncate(self):
        conv = Conversation()
        conv.add(Message.system("System"))
        for i in range(20):
            conv.add_user(f"Message {i}")
        conv.truncate(5)
        assert len(conv) <= 6  # 1 system + 5 recent

    def test_to_messages(self):
        conv = Conversation()
        conv.add_user("Hello")
        msgs = conv.to_messages()
        assert isinstance(msgs, list)
        assert msgs[0]["role"] == "user"


class TestAgentState:
    def test_initial_state(self):
        state = AgentState()
        assert state.status == AgentStatus.IDLE
        assert state.current_step == 0
        assert not state.is_running
        assert not state.is_done

    def test_state_manager_lifecycle(self):
        sm = StateManager(max_steps=5)
        sm.start("Test task")
        assert sm.state.status == AgentStatus.THINKING
        assert sm.state.task == "Test task"

        sm.record_step("thinking", "search", {}, "found it")
        assert sm.state.current_step == 1

        sm.complete()
        assert sm.state.is_done

    def test_should_stop(self):
        sm = StateManager(max_steps=2)
        sm.start("task")
        sm.record_step("t", "a", {}, "o")
        sm.record_step("t", "a", {}, "o")
        assert sm.should_stop()


class TestAgent:
    def test_agent_creation(self):
        agent = Agent(name="TestAgent", description="A test agent")
        assert agent.name == "TestAgent"
        assert len(agent.conversation) == 1  # system message

    def test_agent_with_tools(self):
        calc = CalculatorTool()
        agent = Agent(name="MathAgent", tools=[calc])
        assert "calculator" in agent.tool_names
        assert agent.get_tool("calculator") is calc

    def test_agent_reset(self):
        agent = Agent(name="Test")
        agent.conversation.add_user("hello")
        assert len(agent.conversation) == 2
        agent.reset()
        assert len(agent.conversation) == 1  # only system message

    def test_agent_repr(self):
        agent = Agent(name="MyAgent", tools=[CalculatorTool()])
        assert "MyAgent" in repr(agent)
        assert "calculator" in repr(agent)
