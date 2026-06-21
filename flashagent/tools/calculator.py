"""Mathematical calculation tool with safe expression evaluation."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from flashagent.tools.base import BaseTool


class CalculatorTool(BaseTool):
    """Safely evaluate mathematical expressions.

    Supports basic arithmetic, exponents, trigonometry, logarithms,
    and common mathematical constants (pi, e).
    """

    name = "calculator"
    description = "Evaluate mathematical expressions safely. Supports arithmetic, trig, log, etc."
    parameters = {
        "expression": {"type": "string", "description": "Mathematical expression to evaluate", "required": True},
    }

    SAFE_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    SAFE_FUNCTIONS = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "sqrt": math.sqrt,
        "log": math.log,
        "log10": math.log10,
        "log2": math.log2,
        "exp": math.exp,
        "ceil": math.ceil,
        "floor": math.floor,
        "factorial": math.factorial,
        "radians": math.radians,
        "degrees": math.degrees,
    }

    SAFE_CONSTANTS = {
        "pi": math.pi,
        "e": math.e,
        "tau": math.tau,
        "inf": math.inf,
    }

    async def execute(self, expression: str, **kwargs: Any) -> str:
        try:
            result = self._safe_eval(expression)
            if isinstance(result, float) and result == int(result) and abs(result) < 1e15:
                result = int(result)
            return str(result)
        except (ValueError, TypeError, ZeroDivisionError) as e:
            return f"Math error: {e}"
        except Exception as e:
            return f"Error evaluating '{expression}': {e}"

    def _safe_eval(self, expression: str) -> float | int:
        """Safely evaluate a mathematical expression using AST parsing."""
        tree = ast.parse(expression, mode="eval")
        return self._eval_node(tree.body)

    def _eval_node(self, node: ast.expr) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"Unsupported constant: {node.value}")

        elif isinstance(node, ast.Name):
            if node.id in self.SAFE_CONSTANTS:
                return self.SAFE_CONSTANTS[node.id]
            raise ValueError(f"Unknown variable: {node.id}")

        elif isinstance(node, ast.UnaryOp):
            op_func = self.SAFE_OPERATORS.get(type(node.op))
            if op_func is None:
                raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
            return op_func(self._eval_node(node.operand))

        elif isinstance(node, ast.BinOp):
            op_func = self.SAFE_OPERATORS.get(type(node.op))
            if op_func is None:
                raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            if isinstance(node.op, ast.Pow) and right > 1000:
                raise ValueError("Exponent too large (max 1000)")
            return op_func(left, right)

        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only simple function calls supported")
            func_name = node.func.id
            if func_name not in self.SAFE_FUNCTIONS:
                raise ValueError(f"Unknown function: {func_name}")
            args = [self._eval_node(arg) for arg in node.args]
            return self.SAFE_FUNCTIONS[func_name](*args)

        else:
            raise ValueError(f"Unsupported expression type: {type(node).__name__}")
