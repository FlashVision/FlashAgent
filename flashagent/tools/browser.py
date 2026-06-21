"""Browser automation tool: web page fetching, HTML parsing, form filling, screenshots."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse

from flashagent.tools.base import BaseTool

logger = logging.getLogger(__name__)


class BrowserTool(BaseTool):
    """Web browser automation tool for fetching pages, parsing HTML,
    filling forms, and capturing screenshots.

    Uses httpx for HTTP and BeautifulSoup for HTML parsing.
    Optionally uses Playwright for full browser automation.
    """

    name = "browser"
    description = (
        "Browse the web: fetch pages, extract text, click links, "
        "fill forms, and take screenshots."
    )
    parameters = {
        "action": {
            "type": "string",
            "description": "Action to perform: fetch, extract_text, extract_links, "
                          "fill_form, screenshot, search_page",
            "required": True,
        },
        "url": {"type": "string", "description": "URL to browse", "required": True},
        "selector": {
            "type": "string", "description": "CSS selector for targeting elements",
            "required": False,
        },
        "form_data": {
            "type": "object", "description": "Form data as key-value pairs",
            "required": False,
        },
        "query": {
            "type": "string", "description": "Text to search for on the page",
            "required": False,
        },
    }

    def __init__(
        self,
        timeout: float = 30.0,
        user_agent: Optional[str] = None,
        max_content_length: int = 50_000,
    ) -> None:
        self.timeout = timeout
        self.user_agent = user_agent or (
            "Mozilla/5.0 (FlashAgent/1.0; +https://github.com/flashvision)"
        )
        self.max_content_length = max_content_length
        self._session_cookies: Dict[str, str] = {}

    async def execute(
        self,
        action: str = "fetch",
        url: str = "",
        selector: Optional[str] = None,
        form_data: Optional[Dict[str, str]] = None,
        query: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        if action == "fetch":
            return await self._fetch_page(url)
        elif action == "extract_text":
            return await self._extract_text(url, selector)
        elif action == "extract_links":
            return await self._extract_links(url, selector)
        elif action == "fill_form":
            return await self._fill_form(url, form_data or {})
        elif action == "screenshot":
            return await self._take_screenshot(url)
        elif action == "search_page":
            return await self._search_page(url, query or "")
        else:
            return f"Unknown action: {action}. Available: fetch, extract_text, extract_links, fill_form, screenshot, search_page"

    async def _fetch_page(self, url: str) -> str:
        """Fetch a web page and return cleaned text content."""
        try:
            import httpx
        except ImportError:
            return "Error: httpx not installed. Run: pip install httpx"

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, follow_redirects=True,
            ) as client:
                response = await client.get(
                    url, headers={"User-Agent": self.user_agent},
                )
                response.raise_for_status()

                content_type = response.headers.get("content-type", "")
                if "text/html" in content_type:
                    return self._html_to_text(response.text, url)
                else:
                    text = response.text[:self.max_content_length]
                    return f"Content-Type: {content_type}\n\n{text}"
        except Exception as e:
            return f"Error fetching {url}: {e}"

    async def _extract_text(self, url: str, selector: Optional[str]) -> str:
        """Extract text from specific elements using CSS selectors."""
        try:
            import httpx
            from bs4 import BeautifulSoup
        except ImportError:
            return "Error: httpx and beautifulsoup4 required. Run: pip install httpx beautifulsoup4"

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, follow_redirects=True,
            ) as client:
                response = await client.get(url, headers={"User-Agent": self.user_agent})
                response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")

            if selector:
                elements = soup.select(selector)
                if not elements:
                    return f"No elements found matching selector: {selector}"
                texts = [elem.get_text(strip=True) for elem in elements]
                return "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(texts) if t)
            else:
                for tag in soup(["script", "style", "nav", "footer", "header"]):
                    tag.decompose()
                text = soup.get_text(separator="\n", strip=True)
                return text[:self.max_content_length]
        except Exception as e:
            return f"Error extracting text from {url}: {e}"

    async def _extract_links(self, url: str, selector: Optional[str]) -> str:
        """Extract links from a page."""
        try:
            import httpx
            from bs4 import BeautifulSoup
        except ImportError:
            return "Error: httpx and beautifulsoup4 required."

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, follow_redirects=True,
            ) as client:
                response = await client.get(url, headers={"User-Agent": self.user_agent})
                response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")

            if selector:
                container = soup.select_one(selector)
                links = container.find_all("a", href=True) if container else []
            else:
                links = soup.find_all("a", href=True)

            results = []
            for link in links[:50]:
                href = link["href"]
                text = link.get_text(strip=True) or "[no text]"
                full_url = urljoin(url, href)
                results.append(f"  [{text}]({full_url})")

            if not results:
                return "No links found."
            return f"Found {len(results)} links:\n" + "\n".join(results)
        except Exception as e:
            return f"Error extracting links from {url}: {e}"

    async def _fill_form(self, url: str, form_data: Dict[str, str]) -> str:
        """Submit form data to a URL via POST."""
        try:
            import httpx
        except ImportError:
            return "Error: httpx required."

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, follow_redirects=True,
            ) as client:
                response = await client.post(
                    url, data=form_data,
                    headers={"User-Agent": self.user_agent},
                )
                status = response.status_code
                text = self._html_to_text(response.text, url) if "html" in response.headers.get("content-type", "") else response.text[:5000]
                return f"Form submitted (status {status}):\n{text}"
        except Exception as e:
            return f"Error submitting form to {url}: {e}"

    async def _take_screenshot(self, url: str) -> str:
        """Take a screenshot using Playwright (if available)."""
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            return (
                "Screenshot requires Playwright. Install with:\n"
                "  pip install playwright && playwright install chromium"
            )

        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                page = await browser.new_page()
                await page.goto(url, wait_until="networkidle", timeout=int(self.timeout * 1000))

                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                    path = f.name

                await page.screenshot(path=path, full_page=False)
                await browser.close()

                return f"Screenshot saved to: {path}"
        except Exception as e:
            return f"Screenshot error: {e}"

    async def _search_page(self, url: str, query: str) -> str:
        """Search for text content within a page."""
        try:
            import httpx
            from bs4 import BeautifulSoup
        except ImportError:
            return "Error: httpx and beautifulsoup4 required."

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, follow_redirects=True,
            ) as client:
                response = await client.get(url, headers={"User-Agent": self.user_agent})
                response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()

            text = soup.get_text(separator="\n", strip=True)
            lines = text.split("\n")
            matches = []
            query_lower = query.lower()
            for i, line in enumerate(lines):
                if query_lower in line.lower():
                    context_start = max(0, i - 1)
                    context_end = min(len(lines), i + 2)
                    context = "\n".join(lines[context_start:context_end])
                    matches.append(f"  Match {len(matches)+1}:\n{context}")

            if not matches:
                return f"No matches found for '{query}' on {url}"
            return f"Found {len(matches)} matches for '{query}':\n\n" + "\n\n".join(matches[:10])
        except Exception as e:
            return f"Error searching {url}: {e}"

    def _html_to_text(self, html: str, base_url: str = "") -> str:
        """Convert HTML to readable plain text."""
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "noscript"]):
                tag.decompose()

            title = soup.title.get_text(strip=True) if soup.title else ""
            body = soup.get_text(separator="\n", strip=True)

            lines = [line.strip() for line in body.split("\n") if line.strip()]
            text = "\n".join(lines)

            if title:
                text = f"Title: {title}\n\n{text}"
            return text[:self.max_content_length]
        except ImportError:
            clean = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
            clean = re.sub(r"<style[^>]*>.*?</style>", "", clean, flags=re.DOTALL | re.IGNORECASE)
            clean = re.sub(r"<[^>]+>", " ", clean)
            clean = re.sub(r"\s+", " ", clean).strip()
            return clean[:self.max_content_length]
