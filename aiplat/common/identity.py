"""Who is calling, carried out of band in headers and never in tool arguments.

Three parties appear on a tool call:

* the *agent* (a non-human identity with its own key),
* the *user* it acts for (absent for unattended agents),
* the *tenant* whose data may be touched.

The MCP gateway authenticates the agent, then signs the identity it verified.
MCP servers trust only that signature, so a caller that reaches a server
directly, or an agent that invents a tenant, gets nothing.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass

H_AGENT_ID = "x-agent-id"
H_AGENT_KEY = "x-agent-key"
H_USER = "x-user-id"
H_TENANT = "x-tenant-id"
H_THREAD = "x-thread-id"
H_TRACE = "x-trace-id"
H_VERIFIED_AGENT = "x-verified-agent-id"
H_SIGNATURE = "x-gateway-signature"


@dataclass(frozen=True)
class Caller:
    agent_id: str
    user_id: str  # "" for an unattended agent
    tenant_id: str
    thread_id: str = ""
    trace_id: str = ""

    @property
    def attended(self) -> bool:
        return bool(self.user_id)


def _payload(agent_id: str, user_id: str, tenant_id: str) -> bytes:
    return f"{agent_id}\n{user_id}\n{tenant_id}".encode()


def sign(secret: str, agent_id: str, user_id: str, tenant_id: str) -> str:
    return hmac.new(secret.encode(), _payload(agent_id, user_id, tenant_id), hashlib.sha256).hexdigest()


def verify(secret: str, signature: str, agent_id: str, user_id: str, tenant_id: str) -> bool:
    return hmac.compare_digest(sign(secret, agent_id, user_id, tenant_id), signature or "")


def caller_from_signed_headers(headers: dict[str, str], secret: str) -> Caller:
    """Used by MCP servers. Raises PermissionError unless the gateway signed the request."""
    agent = headers.get(H_VERIFIED_AGENT, "")
    user = headers.get(H_USER, "")
    tenant = headers.get(H_TENANT, "")
    if not agent or not tenant:
        raise PermissionError("missing identity")
    if not verify(secret, headers.get(H_SIGNATURE, ""), agent, user, tenant):
        raise PermissionError("identity not signed by the gateway")
    return Caller(agent, user, tenant, headers.get(H_THREAD, ""), headers.get(H_TRACE, ""))
