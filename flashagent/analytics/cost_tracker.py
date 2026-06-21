"""Cost tracking: token counting, cost calculation, and budget limits."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class TokenUsage:
    """Token usage for a single API call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    timestamp: float = field(default_factory=time.time)

    @property
    def cost(self) -> float:
        """Estimate cost based on model pricing."""
        pricing = CostTracker.MODEL_PRICING.get(self.model)
        if pricing is None:
            for pattern, price in CostTracker.MODEL_PRICING.items():
                if pattern in self.model:
                    pricing = price
                    break
        if pricing is None:
            pricing = {"input": 0.0, "output": 0.0}

        input_cost = self.prompt_tokens * pricing["input"] / 1_000_000
        output_cost = self.completion_tokens * pricing["output"] / 1_000_000
        return input_cost + output_cost


@dataclass
class BudgetAlert:
    """Alert triggered when budget thresholds are crossed."""

    alert_type: str
    message: str
    current_spend: float
    budget_limit: float
    timestamp: float = field(default_factory=time.time)


class CostTracker:
    """Track token usage and costs across models with budget management.

    Features:
    - Per-model and per-session token counting
    - Cost calculation using model-specific pricing
    - Budget limits with alerts and hard stops
    - Usage history and reporting
    """

    MODEL_PRICING: Dict[str, Dict[str, float]] = {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4-turbo": {"input": 10.00, "output": 30.00},
        "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
        "claude-3-opus": {"input": 15.00, "output": 75.00},
        "claude-3-sonnet": {"input": 3.00, "output": 15.00},
        "claude-3-haiku": {"input": 0.25, "output": 1.25},
        "claude-3.5-sonnet": {"input": 3.00, "output": 15.00},
        "claude-4-sonnet": {"input": 3.00, "output": 15.00},
        "gemini-1.5-pro": {"input": 3.50, "output": 10.50},
        "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
        "llama-3-70b": {"input": 0.70, "output": 0.80},
        "llama-3-8b": {"input": 0.10, "output": 0.10},
        "mistral-large": {"input": 3.00, "output": 9.00},
    }

    def __init__(
        self,
        budget_limit: Optional[float] = None,
        warning_threshold: float = 0.8,
        session_id: Optional[str] = None,
    ) -> None:
        self.budget_limit = budget_limit
        self.warning_threshold = warning_threshold
        self.session_id = session_id or f"session_{int(time.time())}"

        self._usage_history: List[TokenUsage] = []
        self._model_totals: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0}
        )
        self._total_cost: float = 0.0
        self._alerts: List[BudgetAlert] = []
        self._warning_sent = False
        self._budget_exceeded = False

    def record(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: Optional[int] = None,
    ) -> TokenUsage:
        """Record token usage for an API call.

        Args:
            model: Model name.
            prompt_tokens: Number of input tokens.
            completion_tokens: Number of output tokens.
            total_tokens: Total tokens (auto-calculated if None).

        Returns:
            TokenUsage record.
        """
        if total_tokens is None:
            total_tokens = prompt_tokens + completion_tokens

        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            model=model,
        )

        self._usage_history.append(usage)
        self._model_totals[model]["prompt_tokens"] += prompt_tokens
        self._model_totals[model]["completion_tokens"] += completion_tokens
        self._model_totals[model]["total_tokens"] += total_tokens
        self._model_totals[model]["calls"] += 1
        self._total_cost += usage.cost

        self._check_budget()
        return usage

    def _check_budget(self) -> None:
        if self.budget_limit is None:
            return

        ratio = self._total_cost / self.budget_limit

        if ratio >= 1.0 and not self._budget_exceeded:
            self._budget_exceeded = True
            alert = BudgetAlert(
                alert_type="budget_exceeded",
                message=f"Budget exceeded: ${self._total_cost:.4f} / ${self.budget_limit:.2f}",
                current_spend=self._total_cost,
                budget_limit=self.budget_limit,
            )
            self._alerts.append(alert)
            logger.warning(alert.message)

        elif ratio >= self.warning_threshold and not self._warning_sent:
            self._warning_sent = True
            alert = BudgetAlert(
                alert_type="budget_warning",
                message=f"Approaching budget limit: ${self._total_cost:.4f} / ${self.budget_limit:.2f} ({ratio:.0%})",
                current_spend=self._total_cost,
                budget_limit=self.budget_limit,
            )
            self._alerts.append(alert)
            logger.warning(alert.message)

    def check_budget(self, estimated_tokens: int = 0, model: str = "") -> bool:
        """Check if there's remaining budget for a request.

        Args:
            estimated_tokens: Estimated tokens for the request.
            model: Model to check pricing for.

        Returns:
            True if within budget, False if would exceed.
        """
        if self.budget_limit is None:
            return True

        if self._budget_exceeded:
            return False

        if estimated_tokens > 0 and model:
            pricing = self.MODEL_PRICING.get(model, {"input": 5.0, "output": 15.0})
            estimated_cost = estimated_tokens * pricing["output"] / 1_000_000
            return (self._total_cost + estimated_cost) <= self.budget_limit

        return self._total_cost < self.budget_limit

    @property
    def total_cost(self) -> float:
        return self._total_cost

    @property
    def total_tokens(self) -> int:
        return sum(u.total_tokens for u in self._usage_history)

    @property
    def total_calls(self) -> int:
        return len(self._usage_history)

    @property
    def remaining_budget(self) -> Optional[float]:
        if self.budget_limit is None:
            return None
        return max(0, self.budget_limit - self._total_cost)

    @property
    def alerts(self) -> List[BudgetAlert]:
        return self._alerts

    def get_model_summary(self) -> Dict[str, Dict[str, Any]]:
        """Get per-model usage summary."""
        summary = {}
        for model, totals in self._model_totals.items():
            pricing = self.MODEL_PRICING.get(model, {"input": 0, "output": 0})
            input_cost = totals["prompt_tokens"] * pricing.get("input", 0) / 1_000_000
            output_cost = totals["completion_tokens"] * pricing.get("output", 0) / 1_000_000
            summary[model] = {
                **totals,
                "cost": round(input_cost + output_cost, 6),
                "avg_tokens_per_call": totals["total_tokens"] // max(totals["calls"], 1),
            }
        return summary

    def get_report(self) -> str:
        """Generate a human-readable cost report."""
        lines = [
            f"Cost Report — Session: {self.session_id}",
            "=" * 50,
            f"Total calls: {self.total_calls}",
            f"Total tokens: {self.total_tokens:,}",
            f"Total cost: ${self._total_cost:.6f}",
        ]

        if self.budget_limit is not None:
            remaining = self.remaining_budget or 0
            lines.append(f"Budget: ${self.budget_limit:.2f} (remaining: ${remaining:.4f})")

        lines.append("\nPer-model breakdown:")
        for model, data in self.get_model_summary().items():
            lines.append(
                f"  {model}: {data['calls']} calls, "
                f"{data['total_tokens']:,} tokens, ${data['cost']:.6f}"
            )

        return "\n".join(lines)

    def reset(self) -> None:
        """Reset all tracking data."""
        self._usage_history.clear()
        self._model_totals.clear()
        self._total_cost = 0.0
        self._alerts.clear()
        self._warning_sent = False
        self._budget_exceeded = False

    @classmethod
    def update_pricing(cls, model: str, input_price: float, output_price: float) -> None:
        """Update or add pricing for a model (per million tokens)."""
        cls.MODEL_PRICING[model] = {"input": input_price, "output": output_price}

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Rough token count estimation (4 chars per token heuristic)."""
        return max(1, len(text) // 4)
