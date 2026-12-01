"""Helpers every MCP server in this sample uses."""

from __future__ import annotations

from typing import Any

from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_http_headers
from fastmcp.tools import ToolResult

from aiplat.common.identity import Caller, caller_from_signed_headers
from aiplat.common.settings import GATEWAY_SIGNING_SECRET

READ = {"readOnlyHint": True, "destructiveHint": False}
WRITE = {"readOnlyHint": False, "destructiveHint": True}


def caller() -> Caller:
    """The verified identity for this call.

    Tenant, user and agent come from headers the gateway signed. No tool takes a
    tenant as an argument, so the model has no way to name someone else's data.
    """
    try:
        return caller_from_signed_headers(get_http_headers(include_all=True), GATEWAY_SIGNING_SECRET)
    except PermissionError as e:
        raise ToolError(f"not permitted: {e}") from e


def table(text: str, columns: list[str], rows: list[dict[str, Any]], title: str) -> ToolResult:
    """Two channels: short text for the model, a structured view for the UI."""
    return ToolResult(
        content=text,
        structured_content={
            "rows": rows,
            "view": {"type": "table", "props": {"title": title, "columns": columns, "rows": rows}},
        },
    )
