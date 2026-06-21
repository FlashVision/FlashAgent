"""HuggingFace local LLM provider for on-device inference."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

from flashagent.llm.base import BaseLLM

logger = logging.getLogger(__name__)


class HuggingFaceLLM(BaseLLM):
    """HuggingFace Transformers-based local LLM.

    Runs models on-device using the transformers pipeline API.
    Supports quantized models (GPTQ, AWQ, bitsandbytes).
    """

    def __init__(self, model: str = "meta-llama/Llama-3-8B-Instruct",
                 temperature: float = 0.7, max_tokens: int = 2048,
                 device: str = "auto", quantization: str | None = None,
                 **kwargs: Any):
        super().__init__(model=model, temperature=temperature,
                         max_tokens=max_tokens, **kwargs)
        self.device = device
        self.quantization = quantization
        self._pipeline = None

    def _load_pipeline(self) -> Any:
        if self._pipeline is None:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
            except ImportError:
                raise ImportError(
                    "transformers and torch required. Install with: pip install flashagent"
                )

            model_kwargs: dict[str, Any] = {"device_map": self.device}

            if self.quantization == "4bit":
                from transformers import BitsAndBytesConfig
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
            elif self.quantization == "8bit":
                from transformers import BitsAndBytesConfig
                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

            tokenizer = AutoTokenizer.from_pretrained(self.model)
            model = AutoModelForCausalLM.from_pretrained(self.model, **model_kwargs)

            self._pipeline = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
            )
        return self._pipeline

    async def generate(self, messages: list[dict[str, Any]],
                       tools: list[dict[str, Any]] | None = None,
                       **kwargs: Any) -> dict[str, Any]:
        pipe = self._load_pipeline()

        prompt = self._format_messages(messages, tools)

        outputs = pipe(
            prompt,
            max_new_tokens=self.max_tokens,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
            return_full_text=False,
        )

        generated_text = outputs[0]["generated_text"]
        return self._parse_output(generated_text)

    async def stream(self, messages: list[dict[str, Any]],
                     tools: list[dict[str, Any]] | None = None,
                     **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        result = await self.generate(messages, tools, **kwargs)
        yield {"content": result["content"], "done": True}

    def _format_messages(self, messages: list[dict[str, Any]],
                         tools: list[dict[str, Any]] | None = None) -> str:
        """Format messages into a chat template string."""
        try:
            pipe = self._load_pipeline()
            tokenizer = pipe.tokenizer
            if hasattr(tokenizer, "apply_chat_template"):
                return tokenizer.apply_chat_template(messages, tokenize=False)
        except Exception:
            pass

        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"<|{role}|>\n{content}")
        parts.append("<|assistant|>\n")
        return "\n".join(parts)

    def _parse_output(self, text: str) -> dict[str, Any]:
        """Parse model output, attempting to extract tool calls if present."""
        import json

        tool_calls = []
        content = text.strip()

        if "```json" in content and "tool_call" in content.lower():
            try:
                json_start = content.index("```json") + 7
                json_end = content.index("```", json_start)
                parsed = json.loads(content[json_start:json_end])
                if "name" in parsed:
                    tool_calls.append({
                        "id": "local_tc_0",
                        "name": parsed["name"],
                        "arguments": parsed.get("arguments", {}),
                    })
                    content = content[:content.index("```json")].strip()
            except (ValueError, json.JSONDecodeError):
                pass

        return {"content": content, "tool_calls": tool_calls}
