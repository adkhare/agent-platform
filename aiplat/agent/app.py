"""Agent service: the HTTP surface of the harness, plus the chat UI.

    POST /v1/turns                      run a turn, answered as Server-Sent Events
    GET  /v1/threads/{id}/events        recorded events, for replay after a reload
    GET  /v1/traces/{trace_id}          spans for one turn
    GET  /v1/tools                      what this agent can call, and what needs approval
    GET  /v1/platform                   tools, LLM spend and MCP audit in one read
    GET  /                              the chat UI

Run:  uvicorn aiplat.agent.app:app --port 8000

Auth here is a stand-in: the caller states its user and tenant in headers. In a
real deployment those come from a verified session token, never from the client.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
import httpx
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, model_validator

from aiplat.agent.context import RunContext, trace_log
from aiplat.agent.harness import SLOTS, build_agent, middleware_names
from aiplat.agent.run import history, run_turn
from aiplat.agent.tools import discover_mcp_tools, search_knowledge
from aiplat.common import settings

state: dict = {"agent": None, "tools": []}


async def _load_tools() -> None:
    """Discover MCP tools, retrying while the gateway comes up. The agent still starts without them."""
    for attempt in range(20):
        try:
            mcp_tools = await discover_mcp_tools(settings.AGENT_ID, settings.AGENT_MCP_KEY)
            state["tools"] = [*mcp_tools, search_knowledge]
            state["agent"] = build_agent(state["tools"])
            return
        except Exception:  # noqa: BLE001
            await asyncio.sleep(min(0.5 * (attempt + 1), 3))
    state["tools"] = [search_knowledge]
    state["agent"] = build_agent(state["tools"])


@asynccontextmanager
async def lifespan(_: FastAPI):
    await _load_tools()
    yield


app = FastAPI(title="Agent service", lifespan=lifespan)


class TurnRequest(BaseModel):
    thread_id: str
    message: str | None = None
    decision: Literal["approve", "reject"] | None = None

    @model_validator(mode="after")
    def _one_of(self):
        if (self.message is None) == (self.decision is None):
            raise ValueError("send exactly one of 'message' or 'decision'")
        return self


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


@app.post("/v1/turns")
async def turns(
    req: TurnRequest,
    x_user_id: str = Header(default=""),
    x_tenant_id: str = Header(default=""),
):
    if not x_user_id or not x_tenant_id:
        raise HTTPException(401, "x-user-id and x-tenant-id are required")
    if req.message is not None and len(req.message) > settings.MAX_INPUT_CHARS:
        raise HTTPException(413, f"message is longer than {settings.MAX_INPUT_CHARS} characters")

    ctx = RunContext(
        agent_id=settings.AGENT_ID,
        agent_key=settings.AGENT_MCP_KEY,
        tenant_id=x_tenant_id,
        user_id=x_user_id,
        thread_id=req.thread_id,
        trace_id=uuid.uuid4().hex,
    )

    async def stream():
        async for event in run_turn(state["agent"], ctx, message=req.message, decision=req.decision):
            yield _sse(event)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Trace-Id": ctx.trace_id})


@app.get("/v1/threads/{thread_id}/events")
async def thread_history(thread_id: str, x_user_id: str = Header(default=""), x_tenant_id: str = Header(default="")):
    return {"events": history(x_tenant_id, x_user_id, thread_id)}


@app.get("/v1/traces/{trace_id}")
async def trace(trace_id: str):
    spans = [s for s in trace_log.read() if s.get("trace_id") == trace_id]
    if not spans:
        raise HTTPException(404, "no such trace")
    return {"trace_id": trace_id, "spans": spans}


@app.get("/v1/tools")
async def tools():
    return {
        "agent_id": settings.AGENT_ID,
        "model_route": settings.AGENT_MODEL,
        "middleware": middleware_names(),
        "slots": [{"slot": s, "why": why} for s, why in SLOTS],
        "tools": [
            {"name": t.name, "needs_approval": bool((t.metadata or {}).get("needs_approval")), "source": (t.metadata or {}).get("source")}
            for t in state["tools"]
        ],
    }


@app.get("/health")
async def health():
    mcp_tools = [t for t in state["tools"] if (t.metadata or {}).get("source") == "mcp"]
    body = {"ok": bool(mcp_tools), "tools": len(state["tools"]), "mcp_tools": len(mcp_tools)}
    return JSONResponse(body, status_code=200 if mcp_tools else 503)


@app.post("/v1/admin/reload-tools")
async def reload_tools():
    """Rediscover tools and swap the compiled agent in one assignment."""
    await _load_tools()
    return {"tools": [t.name for t in state["tools"]]}


@app.get("/v1/platform")
async def platform():
    """One read-only view across the platform for the UI side panel: tools, spend, audit."""
    usage, audit = {}, []
    async with httpx.AsyncClient(timeout=3) as client:
        try:
            usage = (await client.get(f"{settings.LLM_GATEWAY_URL}/v1/usage")).json()
            base = settings.MCP_GATEWAY_URL.rsplit("/mcp", 1)[0]
            audit = (await client.get(f"{base}/audit", params={"limit": 8})).json()["records"]
        except Exception:  # noqa: BLE001 - the panel is best effort
            pass
    return {"agent": await tools(), "usage": usage, "audit": audit}


app.mount("/ui", StaticFiles(directory=settings.UI_DIR), name="ui")


@app.get("/")
async def ui():
    return FileResponse(settings.UI_DIR / "index.html")
