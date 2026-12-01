"""Custom middleware. Each class does one job and owns one slot (see harness.py).

The loop itself is stock `create_agent`. Everything this product adds to it
(guarding input, per-turn context, tracing, tool failure handling) lives here.

Hooks are the synchronous ones because run.py drives the graph in a worker
thread; see the note there.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import re
import secrets
import time
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphBubbleUp

from aiplat.agent.context import RunContext
from aiplat.agent.events import StepFinished, StepStarted, ToolFinished, ToolStarted, validated
from aiplat.agent.tools import ToolCallRejected, tool_title
from aiplat.common import settings
from aiplat.common.pricing import cost_usd
from aiplat.common.store import shape

TOOL_FAILED = "The tool call could not be completed. Do not retry it; tell the user it failed."
_SPOOF = re.compile(r"</?\s*(tool_output|system|assistant)[^>]*>|<\|[a-z_]+\|>", re.I)


class InputGuard(AgentMiddleware):
    """slot: guardrails. Strip markup a user could use to imitate tool output or a system turn.

    Pattern matching is a floor, not a defence: the real controls are that tool
    output is fenced, writes need a structured approval, and policy is enforced
    at the MCP gateway.
    """

    def before_agent(self, state, runtime):
        messages = state["messages"]
        if not messages or not isinstance(messages[-1], HumanMessage):
            return None
        last = messages[-1]
        text = last.content if isinstance(last.content, str) else str(last.content)
        cleaned = _SPOOF.sub("", text)[: settings.MAX_INPUT_CHARS]
        if cleaned == text:
            return None
        return {"messages": [HumanMessage(content=cleaned, id=last.id)]}  # same id replaces in place


class TurnContext(AgentMiddleware):
    """slot: context. Append per-turn facts after the stable prompt.

    The base prompt never changes, so a provider can cache it; what varies per
    turn goes at the end.
    """

    def wrap_model_call(self, request, handler):
        ctx: RunContext = request.runtime.context
        who = f"user {ctx.user_id}" if ctx.user_id else "no user (unattended run)"
        block = (
            f"\n\n## This turn\nAccount: {ctx.tenant_id}. Acting for: {who}. "
            f"Date: {dt.date.today().isoformat()}."
        )
        base = request.system_message.content if request.system_message else ""
        return handler(request.override(system_message=SystemMessage(content=f"{base}{block}")))


class StepTracer(AgentMiddleware):
    """slot: model_call. One span and two events per model call, plus usage and cost."""

    def wrap_model_call(self, request, handler):
        ctx: RunContext = request.runtime.context
        emit = ctx.emit
        ctx.step += 1
        step, started = ctx.step, time.time()
        emit(validated(StepStarted(step=step)))
        try:
            response = handler(request)
        except Exception as e:
            emit(validated(StepFinished(step=step, outcome="failed")))
            ctx.span("model_call", started, step=step, ok=False, error=type(e).__name__)
            raise

        messages = getattr(response, "result", None) or [response]
        ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        usage = (ai.usage_metadata or {}) if ai else {}
        model = (ai.response_metadata or {}).get("model_name", "") if ai else ""
        tin, tout = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        cost = cost_usd(model, tin, tout)

        ctx.usage.model_calls += 1
        ctx.usage.input_tokens += tin
        ctx.usage.output_tokens += tout
        ctx.usage.cost_usd = round(ctx.usage.cost_usd + cost, 6)

        outcome = "calls" if ai and ai.tool_calls else "answer"
        emit(validated(StepFinished(step=step, outcome=outcome, model=model, input_tokens=tin, output_tokens=tout)))
        ctx.span(
            "model_call", started, step=step, ok=True, model=model, input_tokens=tin, output_tokens=tout,
            cost_usd=cost, outcome=outcome, tools=[c["name"] for c in (ai.tool_calls if ai else [])],
        )
        return response


class ToolGuard(AgentMiddleware):
    """slot: tool_failures. Innermost around every tool call.

    * a timeout becomes a fixed failure message (the deadline itself is set in tools.py)
    * fixed failure text: the model never sees a stack trace or an upstream body
    * fenced output: tool results are data, wrapped in a boundary the user cannot forge
    * tool_started / tool_finished events and a trace span
    """

    def wrap_tool_call(self, request, handler):
        call = request.tool_call
        ctx: RunContext = request.runtime.context
        emit = ctx.emit
        meta = (request.tool.metadata or {}) if request.tool else {}
        started = time.time()
        emit(validated(ToolStarted(call_id=call["id"], tool=call["name"], title=tool_title(call["name"], call["args"]), read_only=bool(meta.get("read_only")))))

        ok, views, error = True, [], ""
        try:
            result = handler(request)
            if isinstance(result, ToolMessage) and result.status == "error":
                ok, error = False, "tool_error"
        except GraphBubbleUp:
            raise  # interrupts and control flow are not failures
        except ToolCallRejected as e:
            ok, error = False, "rejected"
            result = ToolMessage(content=f"The call could not be completed: {str(e)[:300]}", tool_call_id=call["id"], name=call["name"], status="error")
        except (TimeoutError, asyncio.TimeoutError):
            ok, error = False, "timeout"
            result = ToolMessage(content=TOOL_FAILED, tool_call_id=call["id"], name=call["name"], status="error")
        except Exception as e:  # noqa: BLE001 - the model must get a result for every call
            ok, error = False, type(e).__name__
            result = ToolMessage(content=TOOL_FAILED, tool_call_id=call["id"], name=call["name"], status="error")

        summary = ""
        if isinstance(result, ToolMessage):
            text = result.content if isinstance(result.content, str) else str(result.content)
            summary = text[:160]
            if ok:
                views = (result.artifact or {}).get("views", []) if isinstance(result.artifact, dict) else []
                boundary = secrets.token_hex(4)
                result.content = f"<tool_output boundary={boundary}>\n{text}\n</tool_output boundary={boundary}>"

        ctx.usage.tool_calls += 1
        emit(validated(ToolFinished(call_id=call["id"], ok=ok, summary=summary, views=views, ms=int((time.time() - started) * 1000))))
        ctx.span("tool_call", started, tool=call["name"], ok=ok, error=error, args_shape=shape(call["args"]))
        return result
