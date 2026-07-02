"""Comprehensive tests for FlashAgent covering all tools, planners, memory, and pipelines."""

import asyncio

import pytest


# ---------------------------------------------------------------------------
# 1. Agent class (observe-think-act cycle)
# ---------------------------------------------------------------------------
class TestAgentComprehensive:
    def test_creation(self):
        from flashagent.core.agent import Agent

        a = Agent(name="Test", description="desc")
        assert a.name == "Test"
        assert len(a.conversation) == 1

    def test_with_tools(self):
        from flashagent.core.agent import Agent
        from flashagent.tools.calculator import CalculatorTool

        a = Agent(name="Math", tools=[CalculatorTool()])
        assert "calculator" in a.tool_names
        assert a.get_tool("calculator") is not None

    def test_reset(self):
        from flashagent.core.agent import Agent

        a = Agent(name="T")
        a.conversation.add_user("hi")
        assert len(a.conversation) == 2
        a.reset()
        assert len(a.conversation) == 1

    def test_repr(self):
        from flashagent.core.agent import Agent
        from flashagent.tools.calculator import CalculatorTool

        a = Agent(name="MyA", tools=[CalculatorTool()])
        r = repr(a)
        assert "MyA" in r and "calculator" in r


# ---------------------------------------------------------------------------
# 2. Message / Conversation
# ---------------------------------------------------------------------------
class TestMessageComprehensive:
    def test_user_message(self):
        from flashagent.core.message import Message, Role

        m = Message.user("Hello")
        assert m.role == Role.USER and m.content == "Hello"

    def test_system_message(self):
        from flashagent.core.message import Message, Role

        m = Message.system("Sys")
        assert m.role == Role.SYSTEM

    def test_assistant_with_tool_calls(self):
        from flashagent.core.message import Message, ToolCall

        tc = ToolCall(name="calc", arguments={"expression": "2+2"})
        m = Message.assistant("calc", tool_calls=[tc])
        assert len(m.tool_calls) == 1

    def test_to_dict(self):
        from flashagent.core.message import Message

        d = Message.user("T").to_dict()
        assert d["role"] == "user" and d["content"] == "T"


class TestConversationComprehensive:
    def test_add_and_len(self):
        from flashagent.core.message import Conversation

        c = Conversation()
        c.add_user("a")
        c.add_assistant("b")
        assert len(c) == 2

    def test_truncate(self):
        from flashagent.core.message import Conversation, Message

        c = Conversation()
        c.add(Message.system("S"))
        for i in range(20):
            c.add_user(f"m{i}")
        c.truncate(5)
        assert len(c) <= 6

    def test_to_messages(self):
        from flashagent.core.message import Conversation

        c = Conversation()
        c.add_user("Hi")
        msgs = c.to_messages()
        assert msgs[0]["role"] == "user"


# ---------------------------------------------------------------------------
# 3. State
# ---------------------------------------------------------------------------
class TestStateComprehensive:
    def test_initial(self):
        from flashagent.core.state import AgentState, AgentStatus

        s = AgentState()
        assert s.status == AgentStatus.IDLE
        assert not s.is_running

    def test_lifecycle(self):
        from flashagent.core.state import StateManager

        sm = StateManager(max_steps=5)
        sm.start("task")
        sm.record_step("think", "act", {}, "result")
        assert sm.state.current_step == 1
        sm.complete()
        assert sm.state.is_done

    def test_should_stop(self):
        from flashagent.core.state import StateManager

        sm = StateManager(max_steps=2)
        sm.start("t")
        sm.record_step("t", "a", {}, "o")
        sm.record_step("t", "a", {}, "o")
        assert sm.should_stop()


# ---------------------------------------------------------------------------
# 4. ALL Tools
# ---------------------------------------------------------------------------
class TestCalculatorToolComprehensive:
    def setup_method(self):
        from flashagent.tools.calculator import CalculatorTool

        self.calc = CalculatorTool()

    def test_add(self):
        assert asyncio.run(self.calc.execute(expression="2+3")) == "5"

    def test_mul(self):
        assert asyncio.run(self.calc.execute(expression="6*7")) == "42"

    def test_div(self):
        assert asyncio.run(self.calc.execute(expression="10/4")) == "2.5"

    def test_complex(self):
        assert asyncio.run(self.calc.execute(expression="(3+4)*2")) == "14"

    def test_sqrt(self):
        assert asyncio.run(self.calc.execute(expression="sqrt(9)")) == "3"

    def test_pi(self):
        assert "3.14" in asyncio.run(self.calc.execute(expression="pi"))

    def test_div_zero(self):
        r = asyncio.run(self.calc.execute(expression="1/0"))
        assert "error" in r.lower() or "Error" in r

    def test_invalid(self):
        r = asyncio.run(self.calc.execute(expression="import os"))
        assert "error" in r.lower() or "Error" in r

    def test_schema(self):
        s = self.calc.to_schema()
        assert s["name"] == "calculator"
        assert "parameters" in s


class TestFileToolsComprehensive:
    def test_read_nonexistent(self):
        from flashagent.tools.file_tools import FileReadTool

        r = asyncio.run(FileReadTool().execute(path="/nonexistent/file.txt"))
        assert "Error" in r or "not found" in r.lower()

    def test_write_and_read(self, tmp_path):
        from flashagent.tools.file_tools import FileReadTool, FileWriteTool

        p = str(tmp_path / "test.txt")
        asyncio.run(FileWriteTool().execute(path=p, content="Hello"))
        result = asyncio.run(FileReadTool().execute(path=p))
        assert "Hello" in result


class TestWebSearchToolComprehensive:
    def test_schema(self):
        from flashagent.tools.web_search import WebSearchTool

        tool = WebSearchTool()
        assert tool.name == "web_search"
        s = tool.to_schema()
        assert "query" in s["parameters"]["properties"]


class TestCodeExecutorToolComprehensive:
    def test_schema(self):
        from flashagent.tools.code_executor import CodeExecutorTool

        tool = CodeExecutorTool()
        assert tool.name == "code_executor"

    def test_disallowed_language(self):
        from flashagent.tools.code_executor import CodeExecutorTool

        tool = CodeExecutorTool(allowed_languages=["python"])
        r = asyncio.run(tool.execute(code="console.log(1)", language="javascript"))
        assert "not allowed" in r

    def test_unsupported_language(self):
        from flashagent.tools.code_executor import CodeExecutorTool

        tool = CodeExecutorTool(allowed_languages=["python", "rust"])
        r = asyncio.run(tool.execute(code="fn main(){}", language="rust"))
        assert "Unsupported" in r


class TestBrowserToolComprehensive:
    def test_schema(self):
        from flashagent.tools.browser import BrowserTool

        tool = BrowserTool()
        assert tool.name == "browser"
        s = tool.to_schema()
        assert "action" in s["parameters"]["properties"]

    def test_html_to_text(self):
        from flashagent.tools.browser import BrowserTool

        tool = BrowserTool()
        text = tool._html_to_text("<html><body><p>Hello</p></body></html>")
        assert "Hello" in text


class TestVisionToolsComprehensive:
    def test_schema(self):
        from flashagent.tools.vision_tools import VisionTool

        tool = VisionTool()
        assert tool.name == "vision_tools"

    def test_nonexistent_image(self):
        from flashagent.tools.vision_tools import VisionTool

        tool = VisionTool()
        r = asyncio.run(tool.execute(image_path="/nonexistent.png"))
        assert "Error" in r

    def test_unsupported_format(self, tmp_path):
        from flashagent.tools.vision_tools import VisionTool

        f = tmp_path / "test.xyz"
        f.write_text("data")
        tool = VisionTool()
        r = asyncio.run(tool.execute(image_path=str(f)))
        assert "Unsupported" in r

    def test_supported_formats(self):
        from flashagent.tools.vision_tools import VisionTool

        assert ".png" in VisionTool.SUPPORTED_FORMATS
        assert ".jpg" in VisionTool.SUPPORTED_FORMATS


class TestToolBase:
    def test_from_function(self):
        from flashagent.tools.base import Tool

        def add(a: int, b: int) -> int:
            return a + b

        tool = Tool(name="add", description="Add", func=add)
        r = asyncio.run(tool.execute(a=3, b=4))
        assert r == "7"


# ---------------------------------------------------------------------------
# 5. MCP Client
# ---------------------------------------------------------------------------
class TestMCPComprehensive:
    def test_jsonrpc_request(self):
        from flashagent.protocols.mcp import JSONRPCMessage

        msg = JSONRPCMessage.request("tools/list", id="t1")
        assert msg["jsonrpc"] == "2.0"
        assert msg["method"] == "tools/list"

    def test_jsonrpc_notification(self):
        from flashagent.protocols.mcp import JSONRPCMessage

        msg = JSONRPCMessage.notification("notifications/initialized")
        assert "id" not in msg

    def test_mcp_tool_schema(self):
        from flashagent.protocols.mcp import MCPToolSchema

        s = MCPToolSchema(
            name="search",
            description="Search",
            input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
        )
        assert s.name == "search"

    def test_mcp_client_stdio(self):
        from flashagent.protocols.mcp import MCPClient

        c = MCPClient.stdio(["echo", "test"])
        assert not c.is_connected

    def test_mcp_client_sse(self):
        from flashagent.protocols.mcp import MCPClient

        c = MCPClient.sse("http://localhost:3000")
        assert not c.is_connected

    def test_mcp_tool_adapter(self):
        from flashagent.protocols.mcp import MCPClient, MCPTool, MCPToolSchema

        schema = MCPToolSchema(name="t", description="desc")
        client = MCPClient.stdio(["echo"])
        tool = MCPTool(client, schema)
        assert tool.name == "t"
        assert tool.to_schema()["name"] == "t"


# ---------------------------------------------------------------------------
# 6. Structured Outputs
# ---------------------------------------------------------------------------
class TestStructuredOutputsComprehensive:
    def test_json_schema_valid(self):
        from flashagent.llm.structured import JSONSchemaValidator

        v = JSONSchemaValidator(
            {"type": "object", "properties": {"n": {"type": "string"}}, "required": ["n"]}
        )
        ok, errs = v.validate({"n": "Alice"})
        assert ok and len(errs) == 0

    def test_json_schema_invalid(self):
        from flashagent.llm.structured import JSONSchemaValidator

        v = JSONSchemaValidator(
            {"type": "object", "properties": {"n": {"type": "string"}}, "required": ["n"]}
        )
        ok, errs = v.validate({"x": 1})
        assert not ok

    def test_regex_constrained(self):
        from flashagent.llm.structured import RegexConstrainedGenerator

        g = RegexConstrainedGenerator(r"\d{4}-\d{2}-\d{2}")
        assert g.validate("2024-01-15")
        assert not g.validate("Jan 15")
        assert g.extract("Date is 2024-01-15.") == "2024-01-15"

    def test_handler_json(self):
        from flashagent.llm.structured import StructuredOutputHandler

        h = StructuredOutputHandler(
            schema={"type": "object", "properties": {"x": {"type": "number"}}}
        )
        r = h.parse('{"x": 42}')
        assert r["valid"] and r["data"]["x"] == 42

    def test_handler_code_block(self):
        from flashagent.llm.structured import StructuredOutputHandler

        h = StructuredOutputHandler()
        r = h.parse('```json\n{"k": "v"}\n```')
        assert r["valid"] and r["data"]["k"] == "v"


# ---------------------------------------------------------------------------
# 7. Guardrails
# ---------------------------------------------------------------------------
class TestGuardrailsComprehensive:
    def test_content_filter_safe(self):
        from flashagent.safety.guardrails import ContentFilter

        assert ContentFilter().check("What is the weather?").passed

    def test_content_filter_blocked(self):
        from flashagent.safety.guardrails import ContentFilter

        r = ContentFilter(min_severity="high").check("create virus for my computer")
        assert not r.passed

    def test_pii_email(self):
        from flashagent.safety.guardrails import PIIDetector

        r = PIIDetector().detect("Contact john@example.com")
        assert not r.passed
        assert "email" in r.metadata["pii_types"]

    def test_pii_redact(self):
        from flashagent.safety.guardrails import PIIDetector

        red = PIIDetector().redact("Email: j@e.com, SSN: 123-45-6789")
        assert "[EMAIL]" in red and "[SSN]" in red

    def test_topic_blocker(self):
        from flashagent.safety.guardrails import TopicBlocker

        b = TopicBlocker(keyword_map={"politics": ["election"]})
        r = b.check("Tell me about the election")
        assert not r.passed

    def test_rate_limiter(self):
        from flashagent.safety.guardrails import RateLimiter

        rl = RateLimiter(max_requests_per_minute=5, max_requests_per_user_per_minute=2)
        rl.check("u1")
        rl.record("u1")
        rl.check("u1")
        rl.record("u1")
        assert not rl.check("u1").passed

    def test_engine_input(self):
        from flashagent.safety.guardrails import GuardrailsEngine

        e = GuardrailsEngine()
        assert e.check_input("2+2?").passed

    def test_engine_output(self):
        from flashagent.safety.guardrails import GuardrailsEngine

        e = GuardrailsEngine()
        assert e.check_output("The answer is 4.").passed


# ---------------------------------------------------------------------------
# 8. Memory
# ---------------------------------------------------------------------------
class TestShortTermMemoryComprehensive:
    def test_add_and_size(self):
        from flashagent.memory.short_term import ShortTermMemory

        m = ShortTermMemory(max_messages=10)
        m.add("a")
        m.add("b")
        assert m.size == 2

    def test_max_capacity(self):
        from flashagent.memory.short_term import ShortTermMemory

        m = ShortTermMemory(max_messages=3)
        for i in range(5):
            m.add(f"m{i}")
        assert m.size == 3

    def test_get_recent(self):
        from flashagent.memory.short_term import ShortTermMemory

        m = ShortTermMemory()
        m.add("old")
        m.add("new")
        r = m.get_recent(1)
        assert r[0]["content"] == "new"

    def test_search(self):
        from flashagent.memory.short_term import ShortTermMemory

        m = ShortTermMemory()
        m.add("Python AI")
        m.add("JavaScript web")
        r = m.search("Python")
        assert len(r) > 0

    def test_clear(self):
        from flashagent.memory.short_term import ShortTermMemory

        m = ShortTermMemory()
        m.add("test")
        m.clear()
        assert m.size == 0

    def test_context_string(self):
        from flashagent.memory.short_term import ShortTermMemory

        m = ShortTermMemory()
        m.add("Hello", role="user")
        ctx = m.get_context_string()
        assert "Hello" in ctx


class TestLongTermMemoryComprehensive:
    def test_add_search(self):
        from flashagent.memory.long_term import LongTermMemory

        m = LongTermMemory(backend="numpy")
        m.add("ML is a subset of AI")
        m.add("Cats are fluffy")
        r = m.search("artificial intelligence", top_k=2)
        assert len(r) <= 2

    def test_clear(self):
        from flashagent.memory.long_term import LongTermMemory

        m = LongTermMemory(backend="numpy")
        m.add("entry")
        m.clear()
        assert m.size == 0


class TestEpisodicMemoryComprehensive:
    def test_lifecycle(self):
        from flashagent.memory.episodic import EpisodicMemory

        m = EpisodicMemory(max_episodes=10)
        m.start_episode("Research")
        m.add_step("Think", "search", "Found")
        ep = m.end_episode("Done", success=True)
        assert ep.success and ep.num_steps == 1

    def test_search(self):
        from flashagent.memory.episodic import EpisodicMemory

        m = EpisodicMemory()
        m.start_episode("Python code")
        m.end_episode("OK", success=True)
        r = m.search("Python")
        assert len(r) > 0

    def test_max_episodes(self):
        from flashagent.memory.episodic import EpisodicMemory

        m = EpisodicMemory(max_episodes=3)
        for i in range(5):
            m.start_episode(f"Task {i}")
            m.end_episode(f"Done {i}")
        assert m.size == 3

    def test_summary(self):
        from flashagent.memory.episodic import EpisodicMemory

        m = EpisodicMemory()
        m.start_episode("T1")
        m.end_episode("D", success=True)
        m.start_episode("T2")
        m.end_episode("F", success=False)
        s = m.get_summary()
        assert s["total_episodes"] == 2
        assert s["success_rate"] == 0.5


# ---------------------------------------------------------------------------
# 9. Planners: ReAct, CoT, ToT
# ---------------------------------------------------------------------------
class TestReActPlannerComprehensive:
    def test_system_prompt(self):
        from flashagent.planning.react import ReActPlanner

        p = ReActPlanner()
        prompt = p.get_system_prompt(["calc", "search"])
        assert "calc" in prompt and "search" in prompt

    def test_heuristic_plan(self):
        from flashagent.planning.react import ReActPlanner

        p = ReActPlanner()
        plan = asyncio.run(p.plan("Test task"))
        assert len(plan.steps) >= 1
        assert plan.task == "Test task"

    def test_parse_plan(self):
        from flashagent.planning.react import ReActPlanner

        p = ReActPlanner()
        content = "1. Analyze\n2. Execute\n3. Verify"
        plan = p._parse_plan("task", content)
        assert len(plan.steps) == 3

    def test_replan_no_llm(self):
        from flashagent.planning.react import ReActPlanner

        p = ReActPlanner()
        original = asyncio.run(p.plan("task"))
        revised = asyncio.run(p.replan("task", original, "failed"))
        assert revised is not None


class TestCoTPlannerComprehensive:
    def test_default_plan(self):
        from flashagent.planning.cot import ChainOfThoughtPlanner

        p = ChainOfThoughtPlanner()
        plan = asyncio.run(p.plan("Test"))
        assert len(plan.steps) >= 1

    def test_estimate_complexity(self):
        from flashagent.planning.cot import ChainOfThoughtPlanner
        from flashagent.planning.planner import TaskStep

        p = ChainOfThoughtPlanner()
        assert p._estimate_complexity([TaskStep(id=1, description="a")]) == "simple"
        assert (
            p._estimate_complexity([TaskStep(id=i, description="a") for i in range(4)]) == "medium"
        )
        assert (
            p._estimate_complexity([TaskStep(id=i, description="a") for i in range(8)]) == "complex"
        )

    def test_parse_cot_response(self):
        from flashagent.planning.cot import ChainOfThoughtPlanner

        p = ChainOfThoughtPlanner()
        content = "1. Step one\n2. Step two\nSome reasoning."
        plan = p._parse_cot_response("task", content)
        assert len(plan.steps) == 2


class TestToTPlannerComprehensive:
    def test_default_plan(self):
        from flashagent.planning.tree_of_thought import TreeOfThoughtPlanner

        p = TreeOfThoughtPlanner()
        plan = asyncio.run(p.plan("Task"))
        assert len(plan.steps) >= 1

    def test_thought_node(self):
        from flashagent.planning.tree_of_thought import ThoughtNode

        root = ThoughtNode("root")
        child = root.add_child("child", score=0.5)
        assert len(root.children) == 1
        assert child.depth == 1
        assert child.get_path() == ["root", "child"]
        assert root.is_leaf is False
        assert child.is_leaf is True

    def test_branch_to_plan(self):
        from flashagent.planning.tree_of_thought import ThoughtNode, TreeOfThoughtPlanner

        p = TreeOfThoughtPlanner()
        node = ThoughtNode("1. Do this\n2. Do that")
        plan = p._branch_to_plan("task", node)
        assert len(plan.steps) >= 1


# ---------------------------------------------------------------------------
# 10. Multi-agent Crew
# ---------------------------------------------------------------------------
class TestCrewComprehensive:
    def test_crew_creation(self):
        from flashagent.orchestration.crew import Crew

        crew = Crew()
        assert len(crew.members) == 0

    def test_add_agent(self):
        from flashagent.orchestration.crew import Crew

        class MockAgent:
            name = "A"
            description = "test"

        crew = Crew()
        crew.add_agent(MockAgent(), role="worker")
        assert len(crew.members) == 1

    def test_coordinator(self):
        from flashagent.orchestration.crew import Crew

        class MockAgent:
            name = "Coord"
            description = "coordinator"

        crew = Crew()
        crew.add_agent(MockAgent(), role="coordinator")
        assert crew.coordinator is not None

    def test_no_agents_raises(self):
        from flashagent.orchestration.crew import Crew

        crew = Crew()
        with pytest.raises(RuntimeError):
            asyncio.run(crew.run("task"))

    def test_crew_result_model(self):
        from flashagent.orchestration.crew import CrewResult

        r = CrewResult(task="test", final_output="done", rounds=1, total_steps=2)
        assert r.task == "test"


# ---------------------------------------------------------------------------
# 11. Cost Tracker
# ---------------------------------------------------------------------------
class TestCostTrackerComprehensive:
    def test_record(self):
        from flashagent.analytics.cost_tracker import CostTracker

        t = CostTracker()
        u = t.record("gpt-4o-mini", prompt_tokens=100, completion_tokens=50)
        assert u.total_tokens == 150
        assert t.total_calls == 1

    def test_cost(self):
        from flashagent.analytics.cost_tracker import CostTracker

        t = CostTracker()
        t.record("gpt-4o-mini", prompt_tokens=1_000_000, completion_tokens=0)
        assert t.total_cost == pytest.approx(0.15, abs=0.01)

    def test_budget(self):
        from flashagent.analytics.cost_tracker import CostTracker

        t = CostTracker(budget_limit=0.01)
        t.record("gpt-4o", prompt_tokens=1_000_000, completion_tokens=0)
        assert not t.check_budget()

    def test_report(self):
        from flashagent.analytics.cost_tracker import CostTracker

        t = CostTracker()
        t.record("gpt-4o-mini", prompt_tokens=100, completion_tokens=50)
        assert "Total calls: 1" in t.get_report()

    def test_model_summary(self):
        from flashagent.analytics.cost_tracker import CostTracker

        t = CostTracker()
        t.record("gpt-4o", prompt_tokens=100, completion_tokens=200)
        t.record("gpt-4o-mini", prompt_tokens=500, completion_tokens=300)
        s = t.get_model_summary()
        assert s["gpt-4o"]["calls"] == 1
        assert s["gpt-4o-mini"]["calls"] == 1

    def test_estimate_tokens(self):
        from flashagent.analytics.cost_tracker import CostTracker

        assert CostTracker.estimate_tokens("Hello world") > 0

    def test_reset(self):
        from flashagent.analytics.cost_tracker import CostTracker

        t = CostTracker()
        t.record("gpt-4o-mini", prompt_tokens=100, completion_tokens=50)
        t.reset()
        assert t.total_calls == 0


# ---------------------------------------------------------------------------
# 12. REST API Serving
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("fastapi"),
    reason="fastapi not installed",
)
class TestServingComprehensive:
    def test_create_app(self):
        from flashagent.serving.api import create_app

        class DummyAgent:
            def run(self, msg):
                return f"Echo: {msg}"

        app = create_app(agent=DummyAgent(), title="Test")
        assert app is not None and app.title == "Test"

    def test_agent_server(self):
        from flashagent.serving.api import AgentServer

        class DummyAgent:
            def run(self, msg):
                return msg

        srv = AgentServer(agent=DummyAgent(), port=9999)
        assert srv.app is not None and srv.port == 9999


# ---------------------------------------------------------------------------
# 13. CLI
# ---------------------------------------------------------------------------
class TestCLIComprehensive:
    def test_main_parser(self):
        from flashagent.cli import main

        assert callable(main)

    def test_version_command(self, capsys):
        import argparse

        from flashagent.cli import cmd_version

        cmd_version(argparse.Namespace())
        out = capsys.readouterr().out
        assert "FlashAgent" in out

    def test_get_version(self):
        from flashagent.cli import get_version

        assert get_version() == "1.0.0"

    def test_check_python(self):
        from flashagent.cli import _check_python

        assert _check_python() is True

    def test_check_import(self):
        from flashagent.cli import _check_import

        assert _check_import("os") is True
        assert _check_import("nonexistent_pkg_xyz") is False


# ---------------------------------------------------------------------------
# 14. Registry
# ---------------------------------------------------------------------------
class TestRegistryComprehensive:
    def test_register_defaults(self):
        from flashagent.registry import Registry

        Registry._register_defaults()
        assert "Agent" in Registry.AGENTS
        assert "calculator" in Registry.TOOLS
        assert "react" in Registry.PLANNERS

    def test_register_agent(self):
        from flashagent.registry import Registry

        @Registry.register_agent("test_agent_comp")
        class TA:
            pass

        assert "test_agent_comp" in Registry.AGENTS

    def test_register_tool(self):
        from flashagent.registry import Registry

        @Registry.register_tool("test_tool_comp")
        class TT:
            name = "test_tool_comp"

        assert "test_tool_comp" in Registry.TOOLS

    def test_get_nonexistent(self):
        from flashagent.registry import Registry

        with pytest.raises(KeyError):
            Registry.get_agent("nonexistent_xyz")

    def test_list_all(self):
        from flashagent.registry import Registry

        Registry._register_defaults()
        all_c = Registry.list_all()
        assert "agents" in all_c and "tools" in all_c

    def test_register_planner(self):
        from flashagent.registry import Registry

        @Registry.register_planner("test_planner_comp")
        class TP:
            name = "test_planner_comp"

        assert "test_planner_comp" in Registry.PLANNERS

    def test_register_memory(self):
        from flashagent.registry import Registry

        @Registry.register_memory("test_mem_comp")
        class TM:
            pass

        assert "test_mem_comp" in Registry.MEMORY_STORES

    def test_register_llm(self):
        from flashagent.registry import Registry

        @Registry.register_llm("test_llm_comp")
        class TL:
            pass

        assert "test_llm_comp" in Registry.LLM_PROVIDERS


# ---------------------------------------------------------------------------
# 15. Integration: create agent → add tools → run task → get result
# ---------------------------------------------------------------------------
class TestIntegrationComprehensive:
    def test_agent_with_calculator_schema(self):
        from flashagent.core.agent import Agent
        from flashagent.tools.calculator import CalculatorTool

        calc = CalculatorTool()
        agent = Agent(name="IntegAgent", tools=[calc])
        assert "calculator" in agent.tool_names
        schema = calc.to_schema()
        assert schema["name"] == "calculator"

    def test_memory_integration(self):
        from flashagent.memory.short_term import ShortTermMemory

        mem = ShortTermMemory(max_messages=10)
        mem.add("User asked about Python", role="user")
        mem.add("Python is a programming language", role="assistant")
        results = mem.search("Python")
        assert len(results) > 0

    def test_planner_produces_steps(self):
        from flashagent.planning.react import ReActPlanner

        p = ReActPlanner()
        plan = asyncio.run(p.plan("Calculate 2+2 and report"))
        assert plan.task == "Calculate 2+2 and report"
        assert len(plan.steps) > 0

    def test_cost_tracking_with_multiple_models(self):
        from flashagent.analytics.cost_tracker import CostTracker

        t = CostTracker(budget_limit=10.0)
        t.record("gpt-4o", prompt_tokens=500, completion_tokens=200)
        t.record("gpt-4o-mini", prompt_tokens=1000, completion_tokens=500)
        assert t.total_calls == 2
        assert t.check_budget()
        s = t.get_model_summary()
        assert len(s) == 2
