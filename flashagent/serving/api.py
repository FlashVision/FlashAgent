"""FastAPI server for deploying FlashAgent agents as REST endpoints with streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

logger = logging.getLogger(__name__)


def create_app(
    agent: Any = None,
    title: str = "FlashAgent API",
    version: str = "1.0.0",
    enable_cors: bool = True,
    api_key: str | None = None,
) -> Any:
    """Create a FastAPI application for serving a FlashAgent.

    Args:
        agent: FlashAgent Agent instance.
        title: API title.
        version: API version.
        enable_cors: Enable CORS middleware.
        api_key: Optional API key for authentication.

    Returns:
        FastAPI application instance.
    """
    try:
        from fastapi import Depends, FastAPI, HTTPException, Request
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import StreamingResponse  # noqa: F401
        from pydantic import BaseModel, Field
    except ImportError:
        raise ImportError(
            "FastAPI serving requires fastapi and uvicorn. "
            "Install with: pip install fastapi uvicorn"
        )

    app = FastAPI(title=title, version=version)

    if enable_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    _state: dict[str, Any] = {
        "agent": agent,
        "sessions": {},
        "request_count": 0,
        "start_time": time.time(),
    }

    class ChatMessage(BaseModel):
        role: str = "user"
        content: str

    class ChatRequest(BaseModel):
        messages: list[ChatMessage]
        stream: bool = False
        max_tokens: int = 4096
        temperature: float = 0.7
        session_id: str | None = None
        tools: list[dict[str, Any]] | None = None

    class ChatResponse(BaseModel):
        id: str
        content: str
        role: str = "assistant"
        session_id: str
        usage: dict[str, int] = Field(default_factory=dict)
        tool_calls: list[dict[str, Any]] | None = None

    class HealthResponse(BaseModel):
        status: str
        uptime_s: float
        request_count: int
        agent_loaded: bool

    async def verify_api_key(request: Request) -> None:
        if api_key is None:
            return
        auth = request.headers.get("Authorization", "")
        key = request.headers.get("X-API-Key", "")
        token = auth.replace("Bearer ", "") if auth.startswith("Bearer ") else key
        if token != api_key:
            raise HTTPException(status_code=401, detail="Invalid API key")

    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        return HealthResponse(
            status="healthy",
            uptime_s=round(time.time() - _state["start_time"], 1),
            request_count=_state["request_count"],
            agent_loaded=_state["agent"] is not None,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: ChatRequest,
        _: None = Depends(verify_api_key),
    ):
        _state["request_count"] += 1
        agent = _state["agent"]
        if agent is None:
            raise HTTPException(status_code=503, detail="No agent loaded")

        session_id = request.session_id or str(uuid.uuid4())
        req_id = str(uuid.uuid4())

        user_messages = [m.content for m in request.messages if m.role == "user"]
        last_message = user_messages[-1] if user_messages else ""

        if request.stream:
            return StreamingResponse(
                _stream_response(agent, last_message, req_id, session_id),
                media_type="text/event-stream",
            )

        try:
            if hasattr(agent, "run"):
                response = await _run_agent(agent, last_message)
            elif hasattr(agent, "generate"):
                response = agent.generate(prompt=last_message, max_new_tokens=request.max_tokens)
            else:
                response = str(agent)

            return ChatResponse(
                id=req_id,
                content=response,
                session_id=session_id,
                usage={"prompt_tokens": len(last_message.split()), "completion_tokens": len(response.split())},
            )
        except Exception as e:
            logger.error(f"Chat error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/v1/agent/run")
    async def agent_run(
        request: ChatRequest,
        _: None = Depends(verify_api_key),
    ):
        """Run the agent with full tool-calling loop."""
        _state["request_count"] += 1
        agent = _state["agent"]
        if agent is None:
            raise HTTPException(status_code=503, detail="No agent loaded")

        session_id = request.session_id or str(uuid.uuid4())
        user_messages = [m.content for m in request.messages if m.role == "user"]
        last_message = user_messages[-1] if user_messages else ""

        try:
            result = await _run_agent(agent, last_message)
            return {
                "id": str(uuid.uuid4()),
                "result": result,
                "session_id": session_id,
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/v1/models")
    async def list_models():
        agent = _state["agent"]
        models = []
        if agent and hasattr(agent, "llm"):
            models.append({
                "id": getattr(agent.llm, "model", "unknown"),
                "object": "model",
            })
        return {"data": models}

    @app.get("/v1/tools")
    async def list_tools():
        agent = _state["agent"]
        if agent and hasattr(agent, "tools"):
            tools = []
            for tool in agent.tools:
                if hasattr(tool, "to_schema"):
                    tools.append(tool.to_schema())
                else:
                    tools.append({"name": getattr(tool, "name", str(tool))})
            return {"tools": tools}
        return {"tools": []}

    return app


async def _run_agent(agent: Any, message: str) -> str:
    """Run agent, handling both sync and async interfaces."""
    import asyncio
    import inspect

    if hasattr(agent, "run"):
        if inspect.iscoroutinefunction(agent.run):
            result = await agent.run(message)
        else:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, agent.run, message)
    elif hasattr(agent, "generate"):
        result = agent.generate(prompt=message)
    else:
        result = str(agent)

    if isinstance(result, dict):
        return result.get("response", result.get("content", json.dumps(result)))  # type: ignore[return-value]
    return str(result)


async def _stream_response(
    agent: Any, message: str, req_id: str, session_id: str,
) -> AsyncIterator[str]:
    """Stream SSE response for chat completions."""
    try:
        full_response = await _run_agent(agent, message)

        words = full_response.split()
        chunk_size = 3
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i+chunk_size])
            if i > 0:
                chunk = " " + chunk

            data = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "choices": [{
                    "index": 0,
                    "delta": {"content": chunk},
                    "finish_reason": None,
                }],
            }
            yield f"data: {json.dumps(data)}\n\n"
            await asyncio.sleep(0.02)

        done_data = {
            "id": req_id,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(done_data)}\n\n"
        yield "data: [DONE]\n\n"

    except Exception as e:
        error = {"error": {"message": str(e)}}
        yield f"data: {json.dumps(error)}\n\n"


class AgentServer:
    """Convenience wrapper to create and run an agent API server.

    Usage:
        server = AgentServer(agent=my_agent, port=8000)
        server.run()  # blocking
    """

    def __init__(
        self,
        agent: Any,
        host: str = "0.0.0.0",
        port: int = 8000,
        api_key: str | None = None,
        title: str = "FlashAgent API",
    ) -> None:
        self.agent = agent
        self.host = host
        self.port = port
        self.app = create_app(
            agent=agent, title=title, api_key=api_key,
        )

    def run(self) -> None:
        """Start the server (blocking)."""
        try:
            import uvicorn
        except ImportError:
            raise ImportError("uvicorn required. Install: pip install uvicorn")
        uvicorn.run(self.app, host=self.host, port=self.port)

    async def run_async(self) -> None:
        """Start the server asynchronously."""
        try:
            import uvicorn
        except ImportError:
            raise ImportError("uvicorn required. Install: pip install uvicorn")
        config = uvicorn.Config(self.app, host=self.host, port=self.port)
        server = uvicorn.Server(config)
        await server.serve()
