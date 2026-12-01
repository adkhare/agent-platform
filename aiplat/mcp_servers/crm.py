"""CRM MCP server: customers and their plans, scoped per tenant.

Run:  uvicorn aiplat.mcp_servers.crm:app --port 8011
"""

from __future__ import annotations

import copy
import json
from typing import Literal

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult

from aiplat.mcp_servers._shared import READ, WRITE, caller, table

mcp = FastMCP(
    name="crm",
    instructions="Customer records. Look a customer up before changing anything about them.",
)

_SEED = {
    "acme": [
        {"id": "C-100", "name": "Globex", "plan": "free", "seats": 12, "owner": "dana@globex.example"},
        {"id": "C-101", "name": "Initech", "plan": "pro", "seats": 40, "owner": "sam@initech.example"},
        {"id": "C-102", "name": "Umbrella", "plan": "enterprise", "seats": 900, "owner": "ops@umbrella.example"},
    ],
    "zenith": [
        {"id": "C-900", "name": "Hooli", "plan": "pro", "seats": 75, "owner": "it@hooli.example"},
    ],
}
_DB = copy.deepcopy(_SEED)


def _customers(tenant: str) -> list[dict]:
    return _DB.setdefault(tenant, [])


@mcp.tool(annotations=READ, output_schema=None)
def list_customers() -> ToolResult:
    """List every customer in the current account with plan and seat count.

    Use for overviews and digests. To act on one customer, use lookup_customer.
    """
    rows = [{k: c[k] for k in ("id", "name", "plan", "seats")} for c in _customers(caller().tenant_id)]
    return table(json.dumps(rows), ["id", "name", "plan", "seats"], rows, "Customers")


@mcp.tool(annotations=READ, output_schema=None)
def lookup_customer(name: str) -> ToolResult:
    """Find one customer by name (case-insensitive, partial match allowed).

    Returns id, name, plan, seats and owner. Use the returned id for any later
    change. If nothing matches, the result says so and lists the names that exist.
    """
    all_ = _customers(caller().tenant_id)
    hits = [c for c in all_ if name and name.lower() in c["name"].lower()]
    if not hits:
        known = ", ".join(c["name"] for c in all_) or "none"
        return ToolResult(content=f"No customer matches '{name}'. Known customers: {known}.")
    return table(json.dumps(hits), ["id", "name", "plan", "seats", "owner"], hits, f"Customer: {hits[0]['name']}")


@mcp.tool(annotations=WRITE)
def update_customer_plan(customer_id: str, plan: Literal["free", "pro", "enterprise"]) -> str:
    """Change a customer's plan. This is a write and needs human approval.

    customer_id must be an id returned by lookup_customer (for example C-101).
    Returns the plan before and after the change.
    """
    for c in _customers(caller().tenant_id):
        if c["id"] == customer_id:
            before, c["plan"] = c["plan"], plan
            return f"{c['name']} ({c['id']}) moved from {before} to {plan}."
    raise ToolError(f"No customer with id '{customer_id}'. Get the id from lookup_customer first.")


@mcp.custom_route("/reset", methods=["POST"])
async def reset(_request):
    """Test hook: restore the seed data so eval runs are repeatable."""
    from starlette.responses import JSONResponse

    _DB.clear()
    _DB.update(copy.deepcopy(_SEED))
    return JSONResponse({"ok": True})


app = mcp.http_app(path="/mcp", stateless_http=True)
