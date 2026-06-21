"""Structured output generation: JSON schema validation, Pydantic parsing,
and regex-constrained generation for FlashAgent LLMs.
"""

from __future__ import annotations

import json
import re
import logging
from typing import Any, Dict, List, Optional, Type, TypeVar, Union

logger = logging.getLogger(__name__)

T = TypeVar("T")


class JSONSchemaValidator:
    """Validates JSON output against a JSON Schema specification."""

    PRIMITIVES = {"string", "number", "integer", "boolean", "null"}

    def __init__(self, schema: Dict[str, Any]) -> None:
        self.schema = schema

    def validate(self, data: Any) -> tuple[bool, list[str]]:
        """Validate data against the schema.

        Returns:
            (is_valid, list_of_errors)
        """
        errors: list[str] = []
        self._validate_node(data, self.schema, "", errors)
        return len(errors) == 0, errors

    def _validate_node(
        self, data: Any, schema: Dict[str, Any], path: str, errors: list[str],
    ) -> None:
        schema_type = schema.get("type")

        if schema_type == "object":
            if not isinstance(data, dict):
                errors.append(f"{path}: expected object, got {type(data).__name__}")
                return
            required = set(schema.get("required", []))
            properties = schema.get("properties", {})
            for key in required:
                if key not in data:
                    errors.append(f"{path}.{key}: required field missing")
            for key, prop_schema in properties.items():
                if key in data:
                    self._validate_node(data[key], prop_schema, f"{path}.{key}", errors)

        elif schema_type == "array":
            if not isinstance(data, list):
                errors.append(f"{path}: expected array, got {type(data).__name__}")
                return
            items_schema = schema.get("items", {})
            min_items = schema.get("minItems", 0)
            max_items = schema.get("maxItems", float("inf"))
            if len(data) < min_items:
                errors.append(f"{path}: array has {len(data)} items, minimum is {min_items}")
            if len(data) > max_items:
                errors.append(f"{path}: array has {len(data)} items, maximum is {max_items}")
            for i, item in enumerate(data):
                self._validate_node(item, items_schema, f"{path}[{i}]", errors)

        elif schema_type == "string":
            if not isinstance(data, str):
                errors.append(f"{path}: expected string, got {type(data).__name__}")
            elif "enum" in schema and data not in schema["enum"]:
                errors.append(f"{path}: value '{data}' not in enum {schema['enum']}")
            elif "pattern" in schema and not re.match(schema["pattern"], data):
                errors.append(f"{path}: does not match pattern '{schema['pattern']}'")

        elif schema_type == "number":
            if not isinstance(data, (int, float)):
                errors.append(f"{path}: expected number, got {type(data).__name__}")
            elif "minimum" in schema and data < schema["minimum"]:
                errors.append(f"{path}: {data} < minimum {schema['minimum']}")
            elif "maximum" in schema and data > schema["maximum"]:
                errors.append(f"{path}: {data} > maximum {schema['maximum']}")

        elif schema_type == "integer":
            if not isinstance(data, int) or isinstance(data, bool):
                errors.append(f"{path}: expected integer, got {type(data).__name__}")

        elif schema_type == "boolean":
            if not isinstance(data, bool):
                errors.append(f"{path}: expected boolean, got {type(data).__name__}")


class PydanticOutputParser:
    """Parse LLM output into Pydantic models with retry logic."""

    def __init__(self, model_class: Any) -> None:
        self.model_class = model_class
        self._schema = self._get_schema()

    def _get_schema(self) -> Dict[str, Any]:
        if hasattr(self.model_class, "model_json_schema"):
            return self.model_class.model_json_schema()
        if hasattr(self.model_class, "schema"):
            return self.model_class.schema()
        return {}

    def parse(self, text: str) -> Any:
        """Parse text output into a Pydantic model instance.

        Tries multiple extraction strategies:
        1. Direct JSON parse
        2. Extract JSON from markdown code blocks
        3. Extract first JSON object from text
        """
        json_str = self._extract_json(text)
        data = json.loads(json_str)

        if hasattr(self.model_class, "model_validate"):
            return self.model_class.model_validate(data)
        return self.model_class(**data)

    def parse_with_retry(
        self, text: str, max_retries: int = 3,
    ) -> tuple[Any, bool]:
        """Parse with fallback strategies.

        Returns:
            (parsed_model_or_None, success_bool)
        """
        for attempt in range(max_retries):
            try:
                result = self.parse(text)
                return result, True
            except (json.JSONDecodeError, Exception) as e:
                logger.debug(f"Parse attempt {attempt+1} failed: {e}")
                text = self._fix_common_json_errors(text)
        return None, False

    def get_format_instructions(self) -> str:
        """Generate LLM prompt instructions for outputting this schema."""
        schema = self._schema
        fields = schema.get("properties", {})
        required = set(schema.get("required", []))

        lines = ["Output your response as a JSON object with the following fields:"]
        for name, prop in fields.items():
            req = " (required)" if name in required else ""
            desc = prop.get("description", "")
            ptype = prop.get("type", "any")
            lines.append(f'  - "{name}": {ptype}{req} — {desc}')

        lines.append("\nRespond ONLY with valid JSON, no additional text.")
        return "\n".join(lines)

    @staticmethod
    def _extract_json(text: str) -> str:
        text = text.strip()
        if text.startswith("{") or text.startswith("["):
            return text

        code_match = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
        if code_match:
            return code_match.group(1).strip()

        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            return brace_match.group(0)

        bracket_match = re.search(r"\[.*\]", text, re.DOTALL)
        if bracket_match:
            return bracket_match.group(0)

        return text

    @staticmethod
    def _fix_common_json_errors(text: str) -> str:
        text = re.sub(r",\s*([}\]])", r"\1", text)
        text = text.replace("'", '"')
        text = re.sub(r"(\w+)\s*:", r'"\1":', text)
        return text


class RegexConstrainedGenerator:
    """Generate LLM outputs constrained by a regular expression.

    Useful for format-controlled outputs like dates, IDs, enums, etc.
    """

    def __init__(self, pattern: str) -> None:
        self.pattern = pattern
        self._compiled = re.compile(pattern)

    def validate(self, text: str) -> bool:
        """Check if text matches the constraint pattern."""
        return bool(self._compiled.fullmatch(text.strip()))

    def extract(self, text: str) -> Optional[str]:
        """Extract the first matching substring."""
        match = self._compiled.search(text)
        return match.group(0) if match else None

    def extract_all(self, text: str) -> List[str]:
        """Extract all matching substrings."""
        return self._compiled.findall(text)

    def get_prompt_hint(self) -> str:
        """Generate a prompt hint describing the expected format."""
        return f"Output must match the pattern: {self.pattern}"


class StructuredOutputHandler:
    """High-level interface for structured output generation.

    Wraps schema validation, Pydantic parsing, and regex constraints
    into a single API that can be used with any FlashAgent LLM.
    """

    def __init__(
        self,
        schema: Optional[Dict[str, Any]] = None,
        pydantic_model: Optional[Any] = None,
        regex_pattern: Optional[str] = None,
    ) -> None:
        self._validator = JSONSchemaValidator(schema) if schema else None
        self._pydantic_parser = PydanticOutputParser(pydantic_model) if pydantic_model else None
        self._regex = RegexConstrainedGenerator(regex_pattern) if regex_pattern else None
        self._schema = schema

    def parse(self, text: str) -> Dict[str, Any]:
        """Parse and validate LLM output text.

        Returns dict with 'data' (parsed output) and 'valid' (bool).
        """
        if self._regex is not None:
            extracted = self._regex.extract(text)
            if extracted is None:
                return {"data": text, "valid": False, "error": "Regex pattern not matched"}
            return {"data": extracted, "valid": True}

        if self._pydantic_parser is not None:
            result, success = self._pydantic_parser.parse_with_retry(text)
            if success:
                data = result.model_dump() if hasattr(result, "model_dump") else result.dict()
                return {"data": data, "valid": True}
            return {"data": None, "valid": False, "error": "Failed to parse Pydantic model"}

        try:
            json_str = PydanticOutputParser._extract_json(text)
            data = json.loads(json_str)
        except (json.JSONDecodeError, Exception) as e:
            return {"data": text, "valid": False, "error": str(e)}

        if self._validator is not None:
            valid, errors = self._validator.validate(data)
            return {"data": data, "valid": valid, "errors": errors}

        return {"data": data, "valid": True}

    def get_system_prompt_addition(self) -> str:
        """Get instructions to add to the system prompt."""
        parts = []
        if self._pydantic_parser:
            parts.append(self._pydantic_parser.get_format_instructions())
        elif self._schema:
            parts.append(
                f"Output your response as JSON matching this schema:\n"
                f"{json.dumps(self._schema, indent=2)}"
            )
        if self._regex:
            parts.append(self._regex.get_prompt_hint())
        return "\n\n".join(parts)
