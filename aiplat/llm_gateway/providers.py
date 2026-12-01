"""Model providers behind the gateway.

Every provider takes an OpenAI chat-completions request body and returns an
OpenAI chat-completions response body. The gateway owns streaming, auth,
limits and accounting, so a provider is only "turn a request into a reply".

* MockProvider    deterministic and offline. A small rule-based stand-in for a
                  model, so the whole platform runs and is testable with no key.
* FlakyProvider   always fails. It exists to demonstrate route fallback.
* OpenAICompat    any OpenAI-compatible endpoint (OpenAI, a local server,
                  a company gateway). Configure with OPENAI_BASE_URL / OPENAI_API_KEY.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from typing import Any

import httpx

from aiplat.common.pricing import estimate_tokens


class ProviderError(Exception):
    """A provider could not serve the request; the gateway may try the next target."""


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return "" if content is None else str(content)


def _completion(model: str, message: dict[str, Any], prompt_text: str) -> dict[str, Any]:
    out_text = _text(message.get("content")) + json.dumps(message.get("tool_calls") or "")
    usage_in, usage_out = estimate_tokens(prompt_text), estimate_tokens(out_text)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": usage_in,
            "completion_tokens": usage_out,
            "total_tokens": usage_in + usage_out,
        },
    }


# --------------------------------------------------------------------------
# Mock model
# --------------------------------------------------------------------------

_PLAN_WORDS = r"(free|pro|enterprise)"
_FENCE = re.compile(r"</?tool_output[^>]*>")


def _customer_name(text: str) -> str:
    m = re.search(r"(?:customer|account|for|of|upgrade|downgrade|move)\s+([A-Z][\w&.-]+)", text)
    return m.group(1) if m else ""


def _steps(user: str) -> list[tuple[str, Any]]:
    """Map a request to an ordered list of (tool-name suffix, argument builder).

    The argument builder sees the user text and the tool results so far, which
    is how a later step uses an id found by an earlier one.
    """
    low = user.lower()
    plan = re.search(_PLAN_WORDS, low)
    ticket = re.search(r"\b(T-\d+)\b", user)

    if plan and re.search(r"upgrade|downgrade|change|move|switch|set", low):
        return [
            ("lookup_customer", lambda u, seen: {"name": _customer_name(u)}),
            (
                "update_customer_plan",
                lambda u, seen: {
                    "customer_id": (re.search(r"\b(C-\d+)\b", seen) or re.search(r"()", "")).group(1),
                    "plan": plan.group(1),
                },
            ),
        ]
    if ticket and re.search(r"close|resolve", low):
        return [("close_ticket", lambda u, seen: {"ticket_id": ticket.group(1)})]
    if re.search(r"\b(open|create|file|raise|log)\s+(a|an|new|another)\b.*\bticket", low):
        return [
            (
                "create_ticket",
                lambda u, seen: {
                    "customer_name": _customer_name(u),
                    "subject": re.sub(r"^.*?ticket\s*(for\s+\S+\s*)?(about|:|saying|that)?\s*", "", u, flags=re.I)[:120]
                    or "New ticket",
                },
            )
        ]
    if re.search(r"ticket", low):
        return [("search_tickets", lambda u, seen: {"status": "open" if "open" in low else ""})]
    if re.search(r"customers\b|all accounts|list .*accounts", low):
        return [("list_customers", lambda u, seen: {})]
    if re.search(r"customer|account|who is|look ?up", low) and _customer_name(user):
        return [("lookup_customer", lambda u, seen: {"name": _customer_name(u)})]
    if re.search(r"policy|refund|sla|how (do|long|much)|what (is|are)|holiday|plans?\b|support", low):
        return [("search_knowledge", lambda u, seen: {"query": u})]
    return []


def mock_reply(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
    """Decide the next assistant message the way a model would: call a tool or answer."""
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    user = _text(messages[last_user].get("content")) if last_user >= 0 else ""
    since = messages[last_user + 1 :]
    made = [tc for m in since if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])]
    results = [_FENCE.sub("", _text(m.get("content"))).strip() for m in since if m.get("role") == "tool"]
    seen = "\n".join(results)

    names = [t["function"]["name"] for t in tools or [] if t.get("type") == "function"]

    def find(suffix: str) -> str | None:
        return next((n for n in names if n == suffix or n.endswith("_" + suffix)), None)

    def say(text: str) -> dict[str, Any]:
        return {"role": "assistant", "content": text}

    if results and re.search(r"rejected|not permitted|denied|could not be completed", results[-1], re.I):
        return say(f"I stopped there and changed nothing further. Reason: {results[-1][:300]}")

    steps = _steps(user)
    if len(made) < len(steps):
        suffix, build = steps[len(made)]
        name = find(suffix)
        if name is None:
            return say(
                f"I can't do that from here: the `{suffix}` tool is not available to this agent."
            )
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_{uuid.uuid4().hex[:10]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(build(user, seen))},
                }
            ],
        }

    if results:
        if len(steps) > 1:
            return say(f"Done. {results[-1][:500]}")
        return say(f"Here is what I found:\n\n{results[-1][:900]}")
    if not user.strip():
        return say("What would you like to do?")
    return say(
        "I can look up customers, change a plan, search, open or close tickets, "
        "and answer questions from the knowledge base. What would you like to do?"
    )


class MockProvider:
    name = "mock"

    async def complete(self, model: str, body: dict[str, Any]) -> dict[str, Any]:
        messages = body.get("messages", [])
        prompt_text = " ".join(_text(m.get("content")) for m in messages)
        return _completion(model, mock_reply(messages, body.get("tools") or []), prompt_text)


class FlakyProvider:
    name = "flaky"

    async def complete(self, model: str, body: dict[str, Any]) -> dict[str, Any]:
        raise ProviderError("flaky provider is down (this is the fallback demo)")


class OpenAICompatProvider:
    name = "openai"

    def __init__(self) -> None:
        self.base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.environ.get("OPENAI_API_KEY", "")

    async def complete(self, model: str, body: dict[str, Any]) -> dict[str, Any]:
        if not self.api_key:
            raise ProviderError("OPENAI_API_KEY is not set")
        payload = {**body, "model": model, "stream": False}
        payload.pop("stream_options", None)
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                r = await client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
        except httpx.HTTPError as e:
            raise ProviderError(f"transport error: {type(e).__name__}") from e
        if r.status_code >= 500 or r.status_code == 429:
            raise ProviderError(f"upstream status {r.status_code}")
        if r.status_code >= 400:
            # A 4xx is the caller's mistake; falling back would only hide it.
            raise ValueError(f"upstream rejected the request ({r.status_code}): {r.text[:300]}")
        return r.json()


PROVIDERS = {p.name: p for p in (MockProvider(), FlakyProvider(), OpenAICompatProvider())}
