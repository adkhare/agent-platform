"""LLM gateway: one OpenAI-compatible endpoint in front of every model provider.

What it adds over calling a provider directly:

* authentication   a key maps to a team
* routing          callers name an alias ("default"); the gateway picks the target
* fallback         the next target is tried when a provider fails
* rate limits      requests per minute, per team
* token budgets    a team that has spent its budget is refused before any call
* cost attribution every request is priced and written to a usage ledger

Run:  uvicorn aiplat.llm_gateway.app:app --port 8001
"""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from typing import Any, AsyncIterator

import yaml
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from aiplat.common.pricing import cost_usd, routes_config
from aiplat.common.settings import CONFIG_DIR
from aiplat.common.store import JsonlLog
from aiplat.llm_gateway.providers import PROVIDERS, ProviderError

app = FastAPI(title="LLM gateway")
usage_log = JsonlLog("llm_usage.jsonl")


class Ledger:
    """In-memory aggregates, rebuilt from the JSONL ledger at startup."""

    def __init__(self) -> None:
        self.teams = yaml.safe_load((CONFIG_DIR / "teams.yaml").read_text())["teams"]
        self.by_key = {t["key"]: name for name, t in self.teams.items()}
        self.tokens: dict[str, int] = defaultdict(int)
        self.cost: dict[str, float] = defaultdict(float)
        self.requests: dict[str, int] = defaultdict(int)
        self.by_model: dict[tuple[str, str], dict[str, float]] = defaultdict(
            lambda: {"requests": 0, "tokens": 0, "cost_usd": 0.0}
        )
        self.window: dict[str, deque[float]] = defaultdict(deque)
        for row in usage_log.read():
            self._add(row)

    def _add(self, row: dict[str, Any]) -> None:
        team, model = row["team"], row["model"]
        self.tokens[team] += row["total_tokens"]
        self.cost[team] += row["cost_usd"]
        self.requests[team] += 1
        m = self.by_model[(team, model)]
        m["requests"] += 1
        m["tokens"] += row["total_tokens"]
        m["cost_usd"] = round(m["cost_usd"] + row["cost_usd"], 6)

    def record(self, row: dict[str, Any]) -> None:
        self._add(usage_log.append(row))

    def check(self, team: str) -> None:
        cfg = self.teams[team]
        now = time.time()
        win = self.window[team]
        while win and now - win[0] > 60:
            win.popleft()
        if len(win) >= cfg["requests_per_minute"]:
            raise HTTPException(429, {"error": {"code": "rate_limited", "message": f"team '{team}' exceeded {cfg['requests_per_minute']} requests per minute"}})
        if self.tokens[team] >= cfg["monthly_token_budget"]:
            raise HTTPException(429, {"error": {"code": "budget_exhausted", "message": f"team '{team}' has used its token budget ({cfg['monthly_token_budget']})"}})
        win.append(now)


ledger = Ledger()


def _team(authorization: str | None) -> str:
    key = (authorization or "").removeprefix("Bearer ").strip()
    team = ledger.by_key.get(key)
    if not team:
        raise HTTPException(401, {"error": {"code": "unauthorized", "message": "unknown API key"}})
    return team


async def _route(alias: str, body: dict[str, Any]) -> tuple[dict[str, Any], str, list[str]]:
    """Try each target for the alias in order. Returns (response, served_by, failures)."""
    targets = routes_config()["routes"].get(alias)
    if not targets:
        raise HTTPException(404, {"error": {"code": "unknown_model", "message": f"no route named '{alias}'"}})
    failures: list[str] = []
    for target in targets:
        provider_name, _, model = target.partition("/")
        provider = PROVIDERS.get(provider_name)
        if provider is None or not model:
            failures.append(f"{target}: not configured")
            continue
        try:
            return await provider.complete(model, body), target, failures
        except ProviderError as e:
            failures.append(f"{target}: {e}")
        except ValueError as e:
            raise HTTPException(400, {"error": {"code": "bad_request", "message": str(e)}}) from e
    raise HTTPException(502, {"error": {"code": "all_providers_failed", "message": "; ".join(failures)}})


def _sse(obj: dict[str, Any] | str) -> str:
    return f"data: {obj if isinstance(obj, str) else json.dumps(obj)}\n\n"


async def _as_stream(resp: dict[str, Any]) -> AsyncIterator[str]:
    """Replay a finished completion as OpenAI streaming chunks.

    Providers here return whole completions, so the gateway does the chunking.
    A production gateway would pass a provider's own stream through instead.
    """
    base = {"id": resp["id"], "object": "chat.completion.chunk", "created": resp["created"], "model": resp["model"]}
    msg = resp["choices"][0]["message"]

    def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    yield _sse(chunk({"role": "assistant", "content": ""}))
    text = msg.get("content") or ""
    words = text.split(" ")
    for i, w in enumerate(words):
        if text:
            yield _sse(chunk({"content": w + (" " if i < len(words) - 1 else "")}))
    for i, tc in enumerate(msg.get("tool_calls") or []):
        yield _sse(chunk({"tool_calls": [{"index": i, "id": tc["id"], "type": "function", "function": tc["function"]}]}))
    yield _sse(chunk({}, resp["choices"][0]["finish_reason"]))
    yield _sse({**base, "choices": [], "usage": resp["usage"]})
    yield _sse("[DONE]")


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, authorization: str | None = Header(default=None)):
    team = _team(authorization)
    ledger.check(team)
    body = await request.json()
    alias = body.get("model", "default")
    started = time.time()

    resp, served_by, failures = await _route(alias, body)

    usage = resp.get("usage") or {}
    model = served_by.partition("/")[2]
    row = {
        "team": team,
        "alias": alias,
        "served_by": served_by,
        "model": model,
        "fallbacks": failures,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "cost_usd": cost_usd(model, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)),
        "latency_ms": int((time.time() - started) * 1000),
        "trace_id": request.headers.get("x-trace-id", ""),
    }
    ledger.record(row)
    resp["model"] = model  # tell the caller what actually served it
    headers = {"x-served-by": served_by, "x-request-cost-usd": str(row["cost_usd"])}

    if body.get("stream"):
        return StreamingResponse(_as_stream(resp), media_type="text/event-stream", headers=headers)
    return JSONResponse(resp, headers=headers)


@app.get("/v1/usage")
async def usage():
    """Cost attribution: what each team has spent, and on which model."""
    return {
        "teams": {
            name: {
                "requests": ledger.requests[name],
                "tokens": ledger.tokens[name],
                "budget": cfg["monthly_token_budget"],
                "budget_used_pct": round(100 * ledger.tokens[name] / cfg["monthly_token_budget"], 2),
                "cost_usd": round(ledger.cost[name], 6),
                "by_model": {m: v for (t, m), v in ledger.by_model.items() if t == name},
            }
            for name, cfg in ledger.teams.items()
        }
    }


@app.get("/health")
async def health():
    return {"ok": True, "routes": list(routes_config()["routes"])}


@app.exception_handler(HTTPException)
async def _http_error(_: Request, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, dict) else {"error": {"code": "error", "message": str(exc.detail)}}
    return JSONResponse(detail, status_code=exc.status_code)
