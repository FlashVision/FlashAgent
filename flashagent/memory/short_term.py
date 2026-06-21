"""Short-term memory — conversation buffer with sliding window."""

from __future__ import annotations

from collections import deque
from typing import Any


class ShortTermMemory:
    """Conversation buffer memory with configurable window size.

    Maintains recent interactions in a FIFO buffer for immediate context.
    Supports relevance-based retrieval within the buffer.
    """

    def __init__(self, max_messages: int = 50):
        self.max_messages = max_messages
        self._buffer: deque[dict[str, Any]] = deque(maxlen=max_messages)
        self._metadata: dict[str, Any] = {}

    def add(self, content: str, role: str = "system", metadata: dict[str, Any] | None = None) -> None:
        """Add a message to short-term memory."""
        import time
        entry = {
            "content": content,
            "role": role,
            "timestamp": time.time(),
            "metadata": metadata or {},
        }
        self._buffer.append(entry)

    def get_recent(self, n: int | None = None) -> list[dict[str, Any]]:
        """Get the N most recent memories."""
        items = list(self._buffer)
        if n is not None:
            return items[-n:]
        return items

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Simple keyword-based search within buffer."""
        query_lower = query.lower()
        scored = []
        for entry in self._buffer:
            content_lower = entry["content"].lower()
            score = sum(1 for word in query_lower.split() if word in content_lower)
            if score > 0:
                scored.append((score, entry))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in scored[:top_k]]

    def get_context_string(self, max_tokens: int = 2000) -> str:
        """Get memory as a formatted context string."""
        lines = []
        char_count = 0
        for entry in reversed(list(self._buffer)):
            line = f"[{entry['role']}] {entry['content']}"
            if char_count + len(line) > max_tokens * 4:
                break
            lines.append(line)
            char_count += len(line)
        lines.reverse()
        return "\n".join(lines)

    def clear(self) -> None:
        """Clear all short-term memory."""
        self._buffer.clear()

    @property
    def size(self) -> int:
        return len(self._buffer)

    def __len__(self) -> int:
        return len(self._buffer)

    def __repr__(self) -> str:
        return f"ShortTermMemory(size={self.size}/{self.max_messages})"
