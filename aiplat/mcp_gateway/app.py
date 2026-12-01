"""MCP gateway: the one door agents use to reach tools.

Agents never hold credentials for the tool servers. They hold one key for this
gateway, which:

1. authenticates the agent (a non-human identity) at the HTTP edge,
2. drops the agent's key and signs the identity it verified, so upstream
   servers trust the gateway and nobody else,
3. lists only the tools that agent's policy allows (deny by default),
4. refuses calls outside policy, including any write from a read-only agent,
5. writes an audit record for every call, allowed or denied.

Upstream servers are mounted as proxies under a namespace: `crm_*`, `tickets_*`.

Run:  uvicorn aiplat.mcp_gateway.app:app --port 8002
"""

from __future__ import annotations

import fnmatch
import json
import time
from typing import Any

import yaml
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server import create_proxy
from fastmcp.server.dependencies import get_http_headers
from fastmcp.server.middleware import Middleware, MiddlewareContext
from starlette.middleware import Middleware as ASGIMiddleware
from starlette.responses import JSONResponse

from aiplat.common import identity as ident
from aiplat.common.settings import CONFIG_DIR, GATEWAY_SIGNING_SECRET
from aiplat.common.store import JsonlLog, shape

POLICY = yaml.safe_load((CONFIG_DIR / "mcp_policy.yaml").read_text())
AGENTS: dict[str, dict[str, Any]] = POLICY["agents"]
audit = JsonlLog("mcp_audit.jsonl")


def allowed(agent_id: str, tool: str) -> bool:
    return any(fnmatch.fnmatch(tool, pat) for pat in AGENTS.get(agent_id, {}).get("allow", []))


def is_read_only(annotations: Any) -> bool:
    return bool(annotations is not None and getattr(annotations, "read_only_hint", None) is True)


# --------------------------------------------------------------------------
# Edge: authenticate the agent, then re-sign
# --------------------------------------------------------------------------


class AgentAuth:
    """Pure ASGI middleware, so it runs before any MCP code sees the request."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/mcp"):
            return await self.app(scope, receive, send)

        headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
        agent_id = headers.get(ident.H_AGENT_ID, "")
        cfg = AGENTS.get(agent_id)
        user, tenant = headers.get(ident.H_USER, ""), headers.get(ident.H_TENANT, "")

        problem = None
        if cfg is None or headers.get(ident.H_AGENT_KEY, "") != cfg["key"]:
            problem = (401, "unknown agent or wrong key")
        elif not tenant:
            problem = (400, "x-tenant-id is required")
        elif cfg.get("requires_user") and not user:
            problem = (403, f"agent '{agent_id}' may only act on behalf of a user")
        if problem:
            audit.append({"event": "auth_denied", "agent": agent_id, "reason": problem[1]})
            return await JSONResponse({"error": problem[1]}, status_code=problem[0])(scope, receive, send)

        # Never forward the agent's secret. Replace it with a signed assertion.
        drop = {ident.H_AGENT_KEY, ident.H_VERIFIED_AGENT, ident.H_SIGNATURE}
        kept = [(k, v) for k, v in scope["headers"] if k.decode().lower() not in drop]
        kept += [
            (ident.H_VERIFIED_AGENT.encode(), agent_id.encode()),
            (ident.H_SIGNATURE.encode(), ident.sign(GATEWAY_SIGNING_SECRET, agent_id, user, tenant).encode()),
        ]
        scope = {**scope, "headers": kept}
        await self.app(scope, receive, send)


# --------------------------------------------------------------------------
# Policy and audit, per MCP operation
# --------------------------------------------------------------------------


class PolicyAndAudit(Middleware):
    def __init__(self) -> None:
        self._annotations: dict[str, Any] = {}

    def _who(self) -> dict[str, str]:
        h = get_http_headers(include_all=True)
        return {
            "agent": h.get(ident.H_VERIFIED_AGENT, ""),
            "user": h.get(ident.H_USER, ""),
            "tenant": h.get(ident.H_TENANT, ""),
            "thread": h.get(ident.H_THREAD, ""),
            "trace_id": h.get(ident.H_TRACE, ""),
        }

    def _visible(self, agent_id: str, tool: Any) -> bool:
        if not allowed(agent_id, tool.name):
            return False
        if AGENTS[agent_id].get("read_only") and not is_read_only(tool.annotations):
            return False
        return True

    async def on_list_tools(self, context: MiddlewareContext, call_next):
        tools = await call_next(context)
        self._annotations = {t.name: t.annotations for t in tools}
        agent_id = self._who()["agent"]
        return [t for t in tools if self._visible(agent_id, t)]

    async def on_call_tool(self, context: MiddlewareContext, call_next):
        who = self._who()
        name, args = context.message.name, context.message.arguments or {}
        record = {"event": "tool_call", **who, "tool": name, "args_shape": shape(args)}

        if name not in self._annotations:  # first call on this pod: learn the annotations
            for t in await context.fastmcp_context.fastmcp.list_tools():
                self._annotations[t.name] = t.annotations

        reason = None
        if not allowed(who["agent"], name):
            reason = "tool not in this agent's allow list"
        elif AGENTS[who["agent"]].get("read_only") and not is_read_only(self._annotations.get(name)):
            reason = "agent is read-only and this tool is not marked read-only"
        if reason:
            audit.append({**record, "decision": "deny", "reason": reason})
            raise ToolError(f"not permitted: {reason}")

        started = time.time()
        try:
            result = await call_next(context)
        except Exception as e:
            audit.append({**record, "decision": "allow", "ok": False, "error": type(e).__name__, "ms": int((time.time() - started) * 1000)})
            raise
        audit.append({**record, "decision": "allow", "ok": True, "ms": int((time.time() - started) * 1000)})
        return result


gateway = FastMCP(
    name="mcp-gateway",
    instructions="Brokered access to internal tools. Tools are namespaced by the system they belong to.",
    middleware=[PolicyAndAudit()],
)
for namespace, url in POLICY["upstreams"].items():
    gateway.mount(create_proxy(url), namespace=namespace)


@gateway.custom_route("/audit", methods=["GET"])
async def read_audit(request):
    limit = int(request.query_params.get("limit", 50))
    return JSONResponse({"records": audit.tail(limit)})


@gateway.custom_route("/health", methods=["GET"])
async def health(_request):
    return JSONResponse({"ok": True, "upstreams": list(POLICY["upstreams"]), "agents": list(AGENTS)})


app = gateway.http_app(path="/mcp", stateless_http=True, middleware=[ASGIMiddleware(AgentAuth)])
