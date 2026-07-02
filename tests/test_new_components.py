"""Tests for new FlashAgent P0 components."""

import pytest


class TestMCPProtocol:
    def test_jsonrpc_message_request(self):
        from flashagent.protocols.mcp import JSONRPCMessage

        msg = JSONRPCMessage.request("tools/list", id="test-1")
        assert msg["jsonrpc"] == "2.0"
        assert msg["method"] == "tools/list"
        assert msg["id"] == "test-1"

    def test_jsonrpc_message_notification(self):
        from flashagent.protocols.mcp import JSONRPCMessage

        msg = JSONRPCMessage.notification("notifications/initialized")
        assert "id" not in msg
        assert msg["method"] == "notifications/initialized"

    def test_mcp_tool_schema(self):
        from flashagent.protocols.mcp import MCPToolSchema

        schema = MCPToolSchema(
            name="search",
            description="Search the web",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
        )
        assert schema.name == "search"
        assert "query" in schema.input_schema["properties"]

    def test_mcp_client_stdio_factory(self):
        from flashagent.protocols.mcp import MCPClient

        client = MCPClient.stdio(["echo", "test"])
        assert not client.is_connected

    def test_mcp_client_sse_factory(self):
        from flashagent.protocols.mcp import MCPClient

        client = MCPClient.sse("http://localhost:3000")
        assert not client.is_connected

    def test_mcp_tool_adapter(self):
        from flashagent.protocols.mcp import MCPClient, MCPTool, MCPToolSchema

        schema = MCPToolSchema(name="test_tool", description="A test tool")
        client = MCPClient.stdio(["echo"])
        tool = MCPTool(client, schema)
        assert tool.name == "test_tool"
        assert tool.description == "A test tool"
        tool_schema = tool.to_schema()
        assert tool_schema["name"] == "test_tool"


class TestStructuredOutputs:
    def test_json_schema_validator_valid(self):
        from flashagent.llm.structured import JSONSchemaValidator

        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
            },
            "required": ["name"],
        }
        validator = JSONSchemaValidator(schema)
        valid, errors = validator.validate({"name": "Alice", "age": 30})
        assert valid
        assert len(errors) == 0

    def test_json_schema_validator_invalid(self):
        from flashagent.llm.structured import JSONSchemaValidator

        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }
        validator = JSONSchemaValidator(schema)
        valid, errors = validator.validate({"age": 30})
        assert not valid
        assert len(errors) > 0

    def test_regex_constrained_generator(self):
        from flashagent.llm.structured import RegexConstrainedGenerator

        gen = RegexConstrainedGenerator(r"\d{4}-\d{2}-\d{2}")
        assert gen.validate("2024-01-15")
        assert not gen.validate("Jan 15 2024")
        assert gen.extract("Date is 2024-01-15.") == "2024-01-15"

    def test_structured_output_handler_json(self):
        from flashagent.llm.structured import StructuredOutputHandler

        handler = StructuredOutputHandler(
            schema={"type": "object", "properties": {"x": {"type": "number"}}},
        )
        result = handler.parse('{"x": 42}')
        assert result["valid"]
        assert result["data"]["x"] == 42

    def test_structured_output_handler_code_block(self):
        from flashagent.llm.structured import StructuredOutputHandler

        handler = StructuredOutputHandler()
        result = handler.parse('Sure! Here is the JSON:\n```json\n{"key": "value"}\n```')
        assert result["valid"]
        assert result["data"]["key"] == "value"


class TestGuardrails:
    def test_content_filter_safe(self):
        from flashagent.safety.guardrails import ContentFilter

        cf = ContentFilter()
        result = cf.check("What is the weather today?")
        assert result.passed

    def test_content_filter_blocked(self):
        from flashagent.safety.guardrails import ContentFilter

        cf = ContentFilter(min_severity="high")
        result = cf.check("create virus for my computer")
        assert not result.passed
        assert result.blocked_by == "content_filter"

    def test_pii_detector_email(self):
        from flashagent.safety.guardrails import PIIDetector

        pii = PIIDetector()
        result = pii.detect("Contact me at john@example.com")
        assert not result.passed
        assert "email" in result.metadata["pii_types"]

    def test_pii_detector_redact(self):
        from flashagent.safety.guardrails import PIIDetector

        pii = PIIDetector()
        redacted = pii.redact("Email: john@example.com, SSN: 123-45-6789")
        assert "[EMAIL]" in redacted
        assert "[SSN]" in redacted
        assert "john@example.com" not in redacted

    def test_topic_blocker(self):
        from flashagent.safety.guardrails import TopicBlocker

        blocker = TopicBlocker(
            keyword_map={"politics": ["election", "democrat", "republican"]},
        )
        result = blocker.check("Tell me about the election results")
        assert not result.passed
        assert result.metadata["topic"] == "politics"

    def test_rate_limiter(self):
        from flashagent.safety.guardrails import RateLimiter

        limiter = RateLimiter(max_requests_per_minute=5, max_requests_per_user_per_minute=3)
        for _ in range(3):
            result = limiter.check("user1")
            assert result.passed
            limiter.record("user1")

        result = limiter.check("user1")
        assert not result.passed

    def test_guardrails_engine(self):
        from flashagent.safety.guardrails import GuardrailsEngine

        engine = GuardrailsEngine()
        result = engine.check_input("What is 2+2?")
        assert result.passed

        out_result = engine.check_output("The answer is 4.")
        assert out_result.passed


class TestBrowserTool:
    def test_browser_tool_schema(self):
        from flashagent.tools.browser import BrowserTool

        tool = BrowserTool()
        assert tool.name == "browser"
        schema = tool.to_schema()
        assert "action" in schema["parameters"]["properties"]
        assert "url" in schema["parameters"]["properties"]

    def test_html_to_text_fallback(self):
        from flashagent.tools.browser import BrowserTool

        tool = BrowserTool()
        html = "<html><body><h1>Title</h1><p>Hello world</p></body></html>"
        text = tool._html_to_text(html)
        assert "Hello world" in text


class TestCostTracker:
    def test_record_usage(self):
        from flashagent.analytics.cost_tracker import CostTracker

        tracker = CostTracker()
        usage = tracker.record("gpt-4o-mini", prompt_tokens=100, completion_tokens=50)
        assert usage.total_tokens == 150
        assert tracker.total_tokens == 150
        assert tracker.total_calls == 1

    def test_cost_calculation(self):
        from flashagent.analytics.cost_tracker import CostTracker

        tracker = CostTracker()
        tracker.record("gpt-4o-mini", prompt_tokens=1_000_000, completion_tokens=0)
        assert tracker.total_cost == pytest.approx(0.15, abs=0.01)

    def test_budget_limit(self):
        from flashagent.analytics.cost_tracker import CostTracker

        tracker = CostTracker(budget_limit=0.01)
        tracker.record("gpt-4o", prompt_tokens=1_000_000, completion_tokens=0)
        assert not tracker.check_budget()
        assert len(tracker.alerts) > 0

    def test_get_report(self):
        from flashagent.analytics.cost_tracker import CostTracker

        tracker = CostTracker()
        tracker.record("gpt-4o-mini", prompt_tokens=100, completion_tokens=50)
        report = tracker.get_report()
        assert "Total calls: 1" in report

    def test_model_summary(self):
        from flashagent.analytics.cost_tracker import CostTracker

        tracker = CostTracker()
        tracker.record("gpt-4o", prompt_tokens=100, completion_tokens=200)
        tracker.record("gpt-4o-mini", prompt_tokens=500, completion_tokens=300)
        summary = tracker.get_model_summary()
        assert "gpt-4o" in summary
        assert "gpt-4o-mini" in summary
        assert summary["gpt-4o"]["calls"] == 1
        assert summary["gpt-4o-mini"]["calls"] == 1

    def test_estimate_tokens(self):
        from flashagent.analytics.cost_tracker import CostTracker

        count = CostTracker.estimate_tokens("Hello world, this is a test.")
        assert count > 0

    def test_reset(self):
        from flashagent.analytics.cost_tracker import CostTracker

        tracker = CostTracker()
        tracker.record("gpt-4o-mini", prompt_tokens=100, completion_tokens=50)
        tracker.reset()
        assert tracker.total_calls == 0
        assert tracker.total_cost == 0.0


@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("fastapi"),
    reason="fastapi not installed",
)
class TestRESTAPIServing:
    def test_create_app(self):
        from flashagent.serving.api import create_app

        class DummyAgent:
            def run(self, message):
                return f"Echo: {message}"

        app = create_app(agent=DummyAgent(), title="Test API")
        assert app is not None
        assert app.title == "Test API"

    def test_agent_server_creation(self):
        from flashagent.serving.api import AgentServer

        class DummyAgent:
            def run(self, message):
                return f"Echo: {message}"

        server = AgentServer(agent=DummyAgent(), port=8001)
        assert server.app is not None
        assert server.port == 8001
