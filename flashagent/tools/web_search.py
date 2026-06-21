"""Web search tool using DuckDuckGo or custom search APIs."""

from __future__ import annotations

import logging
from typing import Any

from flashagent.tools.base import BaseTool

logger = logging.getLogger(__name__)


class WebSearchTool(BaseTool):
    """Search the web for real-time information.

    Uses DuckDuckGo by default; supports custom search backends via httpx.
    """

    name = "web_search"
    description = "Search the web for current information on any topic. Returns relevant snippets."
    parameters = {
        "query": {"type": "string", "description": "Search query", "required": True},
        "max_results": {"type": "integer", "description": "Max results to return", "required": False},
    }

    def __init__(self, max_results: int = 5, backend: str = "duckduckgo"):
        self.max_results = max_results
        self.backend = backend

    async def execute(self, query: str, max_results: int | None = None, **kwargs: Any) -> str:
        n = max_results or self.max_results

        if self.backend == "duckduckgo":
            return await self._search_duckduckgo(query, n)
        else:
            return await self._search_httpx(query, n)

    async def _search_duckduckgo(self, query: str, max_results: int) -> str:
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            return "Error: duckduckgo-search not installed. Run: pip install flashagent[search]"

        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))

            if not results:
                return f"No results found for: {query}"

            formatted = []
            for i, r in enumerate(results, 1):
                title = r.get("title", "")
                body = r.get("body", "")
                href = r.get("href", "")
                formatted.append(f"[{i}] {title}\n    {body}\n    URL: {href}")

            return "\n\n".join(formatted)
        except Exception as e:
            logger.error(f"Search error: {e}")
            return f"Search failed: {e}"

    async def _search_httpx(self, query: str, max_results: int) -> str:
        try:
            import httpx
        except ImportError:
            return "Error: httpx not installed."

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.get(
                    "https://api.duckduckgo.com/",
                    params={"q": query, "format": "json", "no_html": 1},
                )
                data = response.json()

            results = data.get("RelatedTopics", [])[:max_results]
            if not results:
                return f"No results found for: {query}"

            formatted = []
            for i, r in enumerate(results, 1):
                text = r.get("Text", "")
                url = r.get("FirstURL", "")
                if text:
                    formatted.append(f"[{i}] {text}\n    URL: {url}")

            return "\n\n".join(formatted) if formatted else f"No results for: {query}"
        except Exception as e:
            return f"Search failed: {e}"
