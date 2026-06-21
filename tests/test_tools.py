"""Tests for the tools module."""

import pytest
import asyncio

from flashagent.tools.base import BaseTool, Tool
from flashagent.tools.calculator import CalculatorTool
from flashagent.tools.file_tools import FileReadTool, FileWriteTool


class TestCalculatorTool:
    def setup_method(self):
        self.calc = CalculatorTool()

    def test_basic_arithmetic(self):
        assert asyncio.run(self.calc.execute(expression="2 + 3")) == "5"
        assert asyncio.run(self.calc.execute(expression="10 * 5")) == "50"
        assert asyncio.run(self.calc.execute(expression="100 / 4")) == "25"

    def test_complex_expressions(self):
        result = asyncio.run(self.calc.execute(expression="(3 + 4) * 2"))
        assert result == "14"

    def test_math_functions(self):
        result = asyncio.run(self.calc.execute(expression="sqrt(16)"))
        assert result == "4"

    def test_constants(self):
        result = asyncio.run(self.calc.execute(expression="pi"))
        assert "3.14" in result

    def test_division_by_zero(self):
        result = asyncio.run(self.calc.execute(expression="1/0"))
        assert "error" in result.lower() or "Error" in result

    def test_invalid_expression(self):
        result = asyncio.run(self.calc.execute(expression="import os"))
        assert "error" in result.lower() or "Error" in result

    def test_schema(self):
        schema = self.calc.to_schema()
        assert schema["name"] == "calculator"
        assert "description" in schema
        assert "parameters" in schema


class TestToolBase:
    def test_tool_from_function(self):
        def add(a: int, b: int) -> int:
            return a + b

        tool = Tool(name="add", description="Add two numbers", func=add)
        result = asyncio.run(tool.execute(a=3, b=4))
        assert result == "7"

    def test_tool_schema(self):
        tool = Tool(
            name="greet",
            description="Greet someone",
            func=lambda name: f"Hello {name}",
            parameters={"name": {"type": "string", "description": "Name", "required": True}},
        )
        schema = tool.to_schema()
        assert schema["name"] == "greet"
        assert "name" in schema["parameters"]["properties"]


class TestFileTools:
    def test_file_read_nonexistent(self):
        reader = FileReadTool()
        result = asyncio.run(reader.execute(path="/nonexistent/file.txt"))
        assert "Error" in result or "not found" in result.lower()

    def test_file_write_and_read(self, tmp_path):
        test_file = tmp_path / "test.txt"
        writer = FileWriteTool()
        reader = FileReadTool()

        write_result = asyncio.run(writer.execute(path=str(test_file), content="Hello World"))
        assert "Successfully" in write_result

        read_result = asyncio.run(reader.execute(path=str(test_file)))
        assert "Hello World" in read_result
