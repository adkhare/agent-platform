"""Tickets MCP server: support tickets, scoped per tenant.

Run:  uvicorn aiplat.mcp_servers.tickets:app --port 8012
"""

from __future__ import annotations

import copy
import json

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult

from aiplat.mcp_servers._shared import READ, WRITE, caller, table

mcp = FastMCP(name="tickets", instructions="Support tickets. Search before you open a duplicate.")

_SEED = {
    "acme": [
        {"id": "T-1", "customer": "Globex", "subject": "Cannot export report", "status": "open"},
        {"id": "T-2", "customer": "Initech", "subject": "Invoice shows wrong seats", "status": "open"},
        {"id": "T-3", "customer": "Umbrella", "subject": "SSO setup question", "status": "closed"},
    ],
    "zenith": [
        {"id": "T-90", "customer": "Hooli", "subject": "API rate limit", "status": "open"},
    ],
}
_DB = copy.deepcopy(_SEED)


def _tickets(tenant: str) -> list[dict]:
    return _DB.setdefault(tenant, [])


@mcp.tool(annotations=READ, output_schema=None)
def search_tickets(status: str = "", customer: str = "") -> ToolResult:
    """Search tickets in the current account.

    status: "open", "closed", or empty for both. customer: optional name filter.
    Returns id, customer, subject and status for each match.
    """
    rows = [
        t
        for t in _tickets(caller().tenant_id)
        if (not status or t["status"] == status) and (not customer or customer.lower() in t["customer"].lower())
    ]
    return table(json.dumps(rows), ["id", "customer", "subject", "status"], rows, f"Tickets ({len(rows)})")


@mcp.tool(annotations=WRITE)
def create_ticket(customer_name: str, subject: str) -> str:
    """Open a new ticket for a customer. This is a write and needs human approval.

    Returns the new ticket id.
    """
    if not subject.strip():
        raise ToolError("subject must not be empty")
    tickets = _tickets(caller().tenant_id)
    new_id = f"T-{max([int(t['id'][2:]) for t in tickets] or [0]) + 1}"
    tickets.append({"id": new_id, "customer": customer_name or "Unknown", "subject": subject.strip(), "status": "open"})
    return f"Opened {new_id} for {customer_name or 'Unknown'}: {subject.strip()}"


@mcp.tool(annotations=WRITE)
def close_ticket(ticket_id: str) -> str:
    """Close a ticket by id (for example T-2). This is a write and needs human approval."""
    for t in _tickets(caller().tenant_id):
        if t["id"] == ticket_id:
            if t["status"] == "closed":
                return f"{ticket_id} was already closed."
            t["status"] = "closed"
            return f"Closed {ticket_id} ({t['subject']})."
    raise ToolError(f"No ticket with id '{ticket_id}'. Use search_tickets to find the id.")


@mcp.custom_route("/reset", methods=["POST"])
async def reset(_request):
    from starlette.responses import JSONResponse

    _DB.clear()
    _DB.update(copy.deepcopy(_SEED))
    return JSONResponse({"ok": True})


app = mcp.http_app(path="/mcp", stateless_http=True)
