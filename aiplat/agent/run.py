"""Run one turn and translate what the loop does into typed events.

Three sources feed one event stream:

* ctx.emit    events our middleware emitted (steps, tools)
* "messages"  model tokens from the graph, which become text_delta
* "updates"   used only to notice an interrupt (a pause for approval)

The graph runs in a worker thread through its synchronous API, and everything
it produces crosses to the event loop through one queue. Two reasons:

* LangGraph's async interrupts and token streaming need Python 3.11+, and the
  synchronous path behaves the same on every version.
* A turn keeps running if the client disconnects, so a write the user approved
  is not cut off half way. The client finds the outcome in the thread history.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, AsyncIterator, Literal

from langchain_core.messages import AIMessageChunk, HumanMessage
from langgraph.types import Command

from aiplat.agent.context import RunContext
from aiplat.agent.events import (
    PendingAction,
    QuestionAsked,
    RunCompleted,
    RunFailed,
    RunStarted,
    TextDelta,
    UserMessage,
    validated,
)
from aiplat.common.store import JsonlLog

thread_events = JsonlLog("thread_events.jsonl")
Decision = Literal["approve", "reject"]


def thread_key(tenant: str, principal: str, thread_id: str) -> str:
    """The checkpoint key embeds tenant and user, so a guessed thread id cannot cross accounts."""
    return f"{tenant}:{principal}:{thread_id}"


def _config(ctx: RunContext) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_key(ctx.tenant_id, ctx.user_id or ctx.agent_id, ctx.thread_id)}}


def pending_actions(agent, ctx: RunContext) -> list[dict[str, Any]]:
    """The tool calls waiting for a decision on this thread, if it is paused."""
    for interrupt in agent.get_state(_config(ctx)).interrupts or ():
        value = interrupt.value if isinstance(interrupt.value, dict) else {}
        if value.get("action_requests"):
            return list(value["action_requests"])
    return []


def _resume(n: int, decision: Decision, note: str = "The user rejected this action.") -> Command:
    one = {"type": "approve"} if decision == "approve" else {"type": "reject", "message": note}
    return Command(resume={"decisions": [one] * n})


def _drive(agent, ctx: RunContext, message: str | None, decision: Decision | None, put) -> None:
    """Worker thread: run the graph and hand every chunk to `put`."""
    config = _config(ctx)
    try:
        waiting = pending_actions(agent, ctx)
        if decision is not None:
            if not waiting:
                put(("event", RunFailed(code="nothing_to_answer", message="There is no pending approval on this thread.", trace_id=ctx.trace_id)))
                put(("done", "failed"))
                return
            graph_input: Any = _resume(len(waiting), decision)
        else:
            if waiting:
                # A typed message never approves. It dismisses the open card instead.
                quiet, ctx.emit = ctx.emit, lambda event: None
                for _ in agent.stream(_resume(len(waiting), "reject", "The user moved on without approving."), config, context=ctx, stream_mode="updates"):
                    pass
                ctx.emit = quiet
            put(("event", UserMessage(text=message or "")))
            graph_input = {"messages": [HumanMessage(content=message or "")]}

        for mode, chunk in agent.stream(graph_input, config, context=ctx, stream_mode=["messages", "updates"]):
            put((mode, chunk))
        put(("done", "ok"))
    except Exception as e:  # noqa: BLE001
        put(("error", e))


async def run_turn(
    agent,
    ctx: RunContext,
    *,
    message: str | None = None,
    decision: Decision | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Yield validated event dicts for one turn. Exactly one of message / decision is given."""
    started = time.time()
    key = _config(ctx)["configurable"]["thread_id"]
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def put(item) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, item)

    def out(event) -> dict[str, Any]:
        e = validated(event)
        thread_events.append({"thread": key, "event": e})
        return e

    ctx.emit = lambda event: put(("event", event))
    yield out(RunStarted(thread_id=ctx.thread_id, trace_id=ctx.trace_id, agent_id=ctx.agent_id))
    worker = loop.run_in_executor(None, _drive, agent, ctx, message, decision, put)

    paused = False
    try:
        while True:
            mode, chunk = await queue.get()
            if mode == "done":
                if chunk == "failed":
                    return
                break
            if mode == "error":
                raise chunk
            if mode == "event":
                yield out(chunk)
            elif mode == "messages":
                msg, _meta = chunk
                if isinstance(msg, AIMessageChunk) and isinstance(msg.content, str) and msg.content:
                    yield out(TextDelta(text=msg.content))
            elif mode == "updates" and "__interrupt__" in chunk:
                for interrupt in chunk["__interrupt__"]:
                    value = interrupt.value if isinstance(interrupt.value, dict) else {}
                    actions = [
                        PendingAction(tool=a.get("name", ""), args=a.get("args", {}), description=a.get("description", ""))
                        for a in value.get("action_requests", [])
                    ]
                    if actions:
                        paused = True
                        yield out(QuestionAsked(actions=actions))

        status = "input_required" if paused else "completed"
        yield out(RunCompleted(status=status, usage=ctx.usage, trace_id=ctx.trace_id, ms=int((time.time() - started) * 1000)))
        ctx.span("turn", started, status=status, **ctx.usage.model_dump())
    except Exception as e:  # noqa: BLE001 - a client must always get a terminal event
        ctx.span("turn", started, status="failed", error=type(e).__name__, detail=str(e)[:300])
        yield out(RunFailed(code=type(e).__name__, message="The turn failed. See the trace for details.", trace_id=ctx.trace_id))
    finally:
        await asyncio.shield(worker)


def history(tenant: str, user: str, thread_id: str) -> list[dict[str, Any]]:
    key = thread_key(tenant, user, thread_id)
    return [r["event"] for r in thread_events.read() if r.get("thread") == key]
