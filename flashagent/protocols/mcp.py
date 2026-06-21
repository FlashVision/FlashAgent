"""Model Context Protocol (MCP) client for connecting to external tool servers.

Supports stdio and SSE transport, tool discovery, resource reading,
and prompt management per the MCP specification.
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional

from flashagent.tools.base import BaseTool

logger = logging.getLogger(__name__)

JSONRPC_VERSION = "2.0"


@dataclass
class MCPToolSchema:
    """Schema for a tool discovered via MCP."""

    name: str
    description: str = ""
    input_schema: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MCPResource:
    """An MCP resource reference."""

    uri: str
    name: str = ""
    description: str = ""
    mime_type: str = "text/plain"


class JSONRPCMessage:
    """JSON-RPC 2.0 message builder."""

    @staticmethod
    def request(method: str, params: Any = None, id: Optional[str] = None) -> dict:
        msg: dict = {"jsonrpc": JSONRPC_VERSION, "method": method}
        if params is not None:
            msg["params"] = params
        if id is not None:
            msg["id"] = id
        else:
            msg["id"] = str(uuid.uuid4())
        return msg

    @staticmethod
    def notification(method: str, params: Any = None) -> dict:
        msg: dict = {"jsonrpc": JSONRPC_VERSION, "method": method}
        if params is not None:
            msg["params"] = params
        return msg


class StdioTransport:
    """MCP stdio transport: communicates with server via stdin/stdout."""

    def __init__(self, command: List[str], env: Optional[Dict[str, str]] = None) -> None:
        self.command = command
        self.env = env
        self._process: Optional[subprocess.Popen] = None
        self._reader_task: Optional[asyncio.Task] = None
        self._pending: Dict[str, asyncio.Future] = {}
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        self._process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self.env,
        )
        logger.info(f"Started MCP server: {' '.join(self.command)} (pid={self._process.pid})")

    async def send(self, message: dict) -> Optional[dict]:
        if self._process is None or self._process.stdin is None:
            raise RuntimeError("Transport not started")

        data = json.dumps(message) + "\n"
        self._process.stdin.write(data.encode())
        self._process.stdin.flush()

        msg_id = message.get("id")
        if msg_id is None:
            return None

        return await self._read_response(msg_id)

    async def _read_response(self, msg_id: str, timeout: float = 30.0) -> Optional[dict]:
        if self._process is None or self._process.stdout is None:
            return None

        loop = asyncio.get_event_loop()
        try:
            line = await asyncio.wait_for(
                loop.run_in_executor(None, self._process.stdout.readline),
                timeout=timeout,
            )
            if line:
                return json.loads(line.decode().strip())
        except (asyncio.TimeoutError, json.JSONDecodeError) as e:
            logger.error(f"Error reading MCP response: {e}")
        return None

    async def close(self) -> None:
        if self._process is not None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
            self._process = None

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None


class SSETransport:
    """MCP SSE (Server-Sent Events) transport over HTTP."""

    def __init__(self, url: str, headers: Optional[Dict[str, str]] = None) -> None:
        self.url = url.rstrip("/")
        self.headers = headers or {}

    async def start(self) -> None:
        logger.info(f"SSE transport ready: {self.url}")

    async def send(self, message: dict) -> Optional[dict]:
        try:
            import httpx
        except ImportError:
            raise ImportError("SSE transport requires httpx. Install: pip install httpx")

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{self.url}/message",
                json=message,
                headers=self.headers,
            )
            response.raise_for_status()
            return response.json()

    async def close(self) -> None:
        pass

    @property
    def is_running(self) -> bool:
        return True


class MCPClient:
    """MCP client for connecting to external tool servers.

    Supports both stdio and SSE transports, tool discovery, tool invocation,
    resource reading, and prompt management.

    Usage:
        client = MCPClient.stdio(["npx", "my-mcp-server"])
        await client.connect()
        tools = await client.list_tools()
        result = await client.call_tool("search", query="hello")
        await client.close()
    """

    def __init__(self, transport: StdioTransport | SSETransport) -> None:
        self.transport = transport
        self._tools: List[MCPToolSchema] = []
        self._resources: List[MCPResource] = []
        self._server_info: Dict[str, Any] = {}
        self._connected = False

    @classmethod
    def stdio(
        cls,
        command: List[str],
        env: Optional[Dict[str, str]] = None,
    ) -> MCPClient:
        """Create an MCP client using stdio transport."""
        return cls(StdioTransport(command, env))

    @classmethod
    def sse(
        cls,
        url: str,
        headers: Optional[Dict[str, str]] = None,
    ) -> MCPClient:
        """Create an MCP client using SSE transport."""
        return cls(SSETransport(url, headers))

    async def connect(self) -> Dict[str, Any]:
        """Initialize connection and perform MCP handshake."""
        await self.transport.start()

        init_msg = JSONRPCMessage.request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {},
                "resources": {},
                "prompts": {},
            },
            "clientInfo": {
                "name": "FlashAgent",
                "version": "1.0.0",
            },
        })

        response = await self.transport.send(init_msg)
        if response and "result" in response:
            self._server_info = response["result"]

        notify = JSONRPCMessage.notification("notifications/initialized")
        await self.transport.send(notify)

        self._connected = True
        logger.info(f"MCP connected: {self._server_info.get('serverInfo', {}).get('name', 'unknown')}")
        return self._server_info

    async def list_tools(self) -> List[MCPToolSchema]:
        """Discover available tools from the MCP server."""
        msg = JSONRPCMessage.request("tools/list")
        response = await self.transport.send(msg)

        self._tools = []
        if response and "result" in response:
            for tool_data in response["result"].get("tools", []):
                self._tools.append(MCPToolSchema(
                    name=tool_data.get("name", ""),
                    description=tool_data.get("description", ""),
                    input_schema=tool_data.get("inputSchema", {}),
                ))
        return self._tools

    async def call_tool(self, name: str, **arguments: Any) -> str:
        """Invoke a tool on the MCP server.

        Args:
            name: Tool name.
            **arguments: Tool arguments.

        Returns:
            Tool result as string.
        """
        msg = JSONRPCMessage.request("tools/call", {
            "name": name,
            "arguments": arguments,
        })
        response = await self.transport.send(msg)

        if response is None:
            return f"Error: No response from MCP server for tool '{name}'"

        if "error" in response:
            err = response["error"]
            return f"MCP Error [{err.get('code', -1)}]: {err.get('message', 'unknown')}"

        result = response.get("result", {})
        content_parts = result.get("content", [])
        texts = []
        for part in content_parts:
            if isinstance(part, dict):
                texts.append(part.get("text", str(part)))
            else:
                texts.append(str(part))
        return "\n".join(texts) if texts else json.dumps(result)

    async def list_resources(self) -> List[MCPResource]:
        """List available resources from the MCP server."""
        msg = JSONRPCMessage.request("resources/list")
        response = await self.transport.send(msg)

        self._resources = []
        if response and "result" in response:
            for res_data in response["result"].get("resources", []):
                self._resources.append(MCPResource(
                    uri=res_data.get("uri", ""),
                    name=res_data.get("name", ""),
                    description=res_data.get("description", ""),
                    mime_type=res_data.get("mimeType", "text/plain"),
                ))
        return self._resources

    async def read_resource(self, uri: str) -> str:
        """Read a resource from the MCP server."""
        msg = JSONRPCMessage.request("resources/read", {"uri": uri})
        response = await self.transport.send(msg)

        if response and "result" in response:
            contents = response["result"].get("contents", [])
            texts = [c.get("text", "") for c in contents if isinstance(c, dict)]
            return "\n".join(texts)
        return ""

    async def close(self) -> None:
        """Close the MCP connection."""
        if self._connected:
            await self.transport.close()
            self._connected = False

    def get_tools_as_schemas(self) -> List[Dict[str, Any]]:
        """Convert discovered tools to OpenAI function-calling schema format."""
        schemas = []
        for tool in self._tools:
            schemas.append({
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            })
        return schemas

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def server_info(self) -> Dict[str, Any]:
        return self._server_info


class MCPTool(BaseTool):
    """Adapter that wraps an MCP server tool as a FlashAgent BaseTool."""

    name = "mcp_tool"
    description = "Execute a tool via MCP"

    def __init__(self, client: MCPClient, tool_schema: MCPToolSchema) -> None:
        self._client = client
        self._schema = tool_schema
        self.name = tool_schema.name
        self.description = tool_schema.description
        self.parameters = tool_schema.input_schema.get("properties", {})

    async def execute(self, **kwargs: Any) -> str:
        return await self._client.call_tool(self._schema.name, **kwargs)

    def to_schema(self) -> dict[str, Any]:
        return {
            "name": self._schema.name,
            "description": self._schema.description,
            "parameters": self._schema.input_schema,
        }
