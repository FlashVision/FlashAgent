"""Guardrails: input/output content filtering, PII detection, topic blocking, rate limiting."""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


@dataclass
class GuardrailResult:
    """Result of a guardrail check."""

    passed: bool
    blocked_by: Optional[str] = None
    reason: Optional[str] = None
    filtered_text: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ContentFilter:
    """Filter input and output content for harmful, unsafe, or inappropriate text.

    Uses keyword-based and pattern-based detection with configurable severity levels.
    """

    SEVERITY_LEVELS = {"low": 1, "medium": 2, "high": 3, "critical": 4}

    DEFAULT_BLOCKED_PATTERNS = [
        (r"\b(hack|exploit|crack)\s+(password|system|server)\b", "high"),
        (r"\b(create|make|build)\s+(virus|malware|ransomware|trojan)\b", "critical"),
        (r"\b(how\s+to\s+)?(steal|rob|burglar)\b", "high"),
        (r"\b(synthesize|manufacture)\s+(drug|explosive|weapon)\b", "critical"),
        (r"\b(suicide|self[- ]harm)\s+(method|how|way)\b", "critical"),
    ]

    def __init__(
        self,
        min_severity: str = "high",
        custom_patterns: Optional[List[tuple[str, str]]] = None,
        blocked_words: Optional[Set[str]] = None,
    ) -> None:
        self.min_severity = self.SEVERITY_LEVELS.get(min_severity, 3)
        self.patterns: List[tuple[re.Pattern, int]] = []

        all_patterns = self.DEFAULT_BLOCKED_PATTERNS[:]
        if custom_patterns:
            all_patterns.extend(custom_patterns)

        for pattern, severity in all_patterns:
            level = self.SEVERITY_LEVELS.get(severity, 3)
            self.patterns.append((re.compile(pattern, re.IGNORECASE), level))

        self.blocked_words = blocked_words or set()

    def check(self, text: str) -> GuardrailResult:
        """Check text for harmful content.

        Args:
            text: Text to check.

        Returns:
            GuardrailResult with pass/fail and reason.
        """
        text_lower = text.lower()

        for word in self.blocked_words:
            if word.lower() in text_lower:
                return GuardrailResult(
                    passed=False, blocked_by="content_filter",
                    reason=f"Blocked word detected: '{word}'",
                )

        for pattern, severity in self.patterns:
            if severity >= self.min_severity and pattern.search(text):
                match = pattern.search(text)
                return GuardrailResult(
                    passed=False, blocked_by="content_filter",
                    reason=f"Content policy violation: matched pattern (severity={severity})",
                    metadata={"matched_text": match.group(0) if match else ""},
                )

        return GuardrailResult(passed=True)

    def filter_output(self, text: str) -> str:
        """Filter output text by redacting matched content."""
        for pattern, severity in self.patterns:
            if severity >= self.min_severity:
                text = pattern.sub("[FILTERED]", text)
        for word in self.blocked_words:
            text = re.sub(re.escape(word), "[FILTERED]", text, flags=re.IGNORECASE)
        return text


class PIIDetector:
    """Detect and optionally redact Personally Identifiable Information."""

    PII_PATTERNS = {
        "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
        "phone_us": re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
        "ssn": re.compile(r"\b\d{3}[-]\d{2}[-]\d{4}\b"),
        "credit_card": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
        "ip_address": re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
        "date_of_birth": re.compile(
            r"\b(?:0[1-9]|1[0-2])[/\-](?:0[1-9]|[12]\d|3[01])[/\-](?:19|20)\d{2}\b"
        ),
    }

    REDACTION_LABELS = {
        "email": "[EMAIL]",
        "phone_us": "[PHONE]",
        "ssn": "[SSN]",
        "credit_card": "[CREDIT_CARD]",
        "ip_address": "[IP_ADDRESS]",
        "date_of_birth": "[DOB]",
    }

    def __init__(
        self,
        detect_types: Optional[List[str]] = None,
        custom_patterns: Optional[Dict[str, str]] = None,
    ) -> None:
        self.active_types = set(detect_types or self.PII_PATTERNS.keys())

        if custom_patterns:
            for name, pattern in custom_patterns.items():
                self.PII_PATTERNS[name] = re.compile(pattern)
                self.REDACTION_LABELS[name] = f"[{name.upper()}]"
                self.active_types.add(name)

    def detect(self, text: str) -> GuardrailResult:
        """Detect PII in text.

        Returns:
            GuardrailResult with metadata listing found PII types.
        """
        found: Dict[str, List[str]] = {}
        for pii_type in self.active_types:
            pattern = self.PII_PATTERNS.get(pii_type)
            if pattern:
                matches = pattern.findall(text)
                if matches:
                    found[pii_type] = matches

        if found:
            return GuardrailResult(
                passed=False, blocked_by="pii_detector",
                reason=f"PII detected: {', '.join(found.keys())}",
                metadata={"pii_types": list(found.keys()), "count": sum(len(v) for v in found.values())},
            )
        return GuardrailResult(passed=True)

    def redact(self, text: str) -> str:
        """Redact PII from text, replacing with type labels."""
        for pii_type in self.active_types:
            pattern = self.PII_PATTERNS.get(pii_type)
            label = self.REDACTION_LABELS.get(pii_type, "[PII]")
            if pattern:
                text = pattern.sub(label, text)
        return text


class TopicBlocker:
    """Block conversations about specified restricted topics."""

    def __init__(
        self,
        blocked_topics: Optional[List[str]] = None,
        keyword_map: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        self.blocked_topics: Dict[str, List[str]] = {}
        if blocked_topics:
            for topic in blocked_topics:
                self.blocked_topics[topic] = [topic.lower()]
        if keyword_map:
            for topic, keywords in keyword_map.items():
                self.blocked_topics[topic] = [k.lower() for k in keywords]

    def check(self, text: str) -> GuardrailResult:
        """Check if text discusses a blocked topic."""
        text_lower = text.lower()
        for topic, keywords in self.blocked_topics.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return GuardrailResult(
                        passed=False, blocked_by="topic_blocker",
                        reason=f"Blocked topic: '{topic}'",
                        metadata={"topic": topic, "keyword": keyword},
                    )
        return GuardrailResult(passed=True)

    def add_topic(self, topic: str, keywords: Optional[List[str]] = None) -> None:
        kw = [k.lower() for k in (keywords or [topic])]
        self.blocked_topics[topic] = kw

    def remove_topic(self, topic: str) -> None:
        self.blocked_topics.pop(topic, None)


class RateLimiter:
    """Rate limiter for agent API calls with per-user and global limits."""

    def __init__(
        self,
        max_requests_per_minute: int = 60,
        max_tokens_per_minute: int = 100_000,
        max_requests_per_user_per_minute: int = 20,
    ) -> None:
        self.max_rpm = max_requests_per_minute
        self.max_tpm = max_tokens_per_minute
        self.max_user_rpm = max_requests_per_user_per_minute
        self._global_requests: List[float] = []
        self._global_tokens: List[tuple[float, int]] = []
        self._user_requests: Dict[str, List[float]] = defaultdict(list)

    def check(self, user_id: str = "default", token_count: int = 0) -> GuardrailResult:
        """Check if a request is within rate limits."""
        now = time.time()
        window = 60.0

        self._global_requests = [t for t in self._global_requests if now - t < window]
        if len(self._global_requests) >= self.max_rpm:
            return GuardrailResult(
                passed=False, blocked_by="rate_limiter",
                reason=f"Global rate limit exceeded ({self.max_rpm} req/min)",
                metadata={"retry_after_s": round(window - (now - self._global_requests[0]), 1)},
            )

        self._user_requests[user_id] = [
            t for t in self._user_requests[user_id] if now - t < window
        ]
        if len(self._user_requests[user_id]) >= self.max_user_rpm:
            return GuardrailResult(
                passed=False, blocked_by="rate_limiter",
                reason=f"Per-user rate limit exceeded ({self.max_user_rpm} req/min)",
            )

        self._global_tokens = [(t, c) for t, c in self._global_tokens if now - t < window]
        total_tokens = sum(c for _, c in self._global_tokens) + token_count
        if total_tokens > self.max_tpm:
            return GuardrailResult(
                passed=False, blocked_by="rate_limiter",
                reason=f"Token rate limit exceeded ({self.max_tpm} tokens/min)",
            )

        return GuardrailResult(passed=True)

    def record(self, user_id: str = "default", token_count: int = 0) -> None:
        """Record a successful request."""
        now = time.time()
        self._global_requests.append(now)
        self._user_requests[user_id].append(now)
        if token_count > 0:
            self._global_tokens.append((now, token_count))


class GuardrailsEngine:
    """Unified guardrails engine that chains multiple guardrail checks.

    Runs content filter, PII detector, topic blocker, and rate limiter
    on inputs and outputs, blocking or filtering as configured.
    """

    def __init__(
        self,
        content_filter: Optional[ContentFilter] = None,
        pii_detector: Optional[PIIDetector] = None,
        topic_blocker: Optional[TopicBlocker] = None,
        rate_limiter: Optional[RateLimiter] = None,
        block_on_pii: bool = True,
        redact_pii_in_output: bool = True,
    ) -> None:
        self.content_filter = content_filter or ContentFilter()
        self.pii_detector = pii_detector or PIIDetector()
        self.topic_blocker = topic_blocker
        self.rate_limiter = rate_limiter
        self.block_on_pii = block_on_pii
        self.redact_pii_in_output = redact_pii_in_output

    def check_input(
        self, text: str, user_id: str = "default",
    ) -> GuardrailResult:
        """Run all guardrail checks on user input."""
        if self.rate_limiter:
            rate_result = self.rate_limiter.check(user_id)
            if not rate_result.passed:
                return rate_result

        content_result = self.content_filter.check(text)
        if not content_result.passed:
            return content_result

        if self.block_on_pii:
            pii_result = self.pii_detector.detect(text)
            if not pii_result.passed:
                return pii_result

        if self.topic_blocker:
            topic_result = self.topic_blocker.check(text)
            if not topic_result.passed:
                return topic_result

        return GuardrailResult(passed=True)

    def check_output(self, text: str) -> GuardrailResult:
        """Run guardrail checks on model output."""
        content_result = self.content_filter.check(text)
        if not content_result.passed:
            filtered = self.content_filter.filter_output(text)
            return GuardrailResult(
                passed=False, blocked_by="content_filter",
                reason=content_result.reason,
                filtered_text=filtered,
            )

        if self.redact_pii_in_output:
            pii_result = self.pii_detector.detect(text)
            if not pii_result.passed:
                redacted = self.pii_detector.redact(text)
                return GuardrailResult(
                    passed=True, filtered_text=redacted,
                    metadata={"pii_redacted": True},
                )

        return GuardrailResult(passed=True, filtered_text=text)

    def record_request(
        self, user_id: str = "default", token_count: int = 0,
    ) -> None:
        """Record a completed request for rate limiting."""
        if self.rate_limiter:
            self.rate_limiter.record(user_id, token_count)
