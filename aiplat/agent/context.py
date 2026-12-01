"""Per-run context: things a run needs but a checkpoint must never store.

Identity, credentials and counters live here and are passed as `context=` on
each run. Checkpointed state holds only the conversation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from aiplat.agent.events import Usage
from aiplat.common.store import JsonlLog

trace_log = JsonlLog("traces.jsonl")


@dataclass
class RunContext:
    agent_id: str
    agent_key: str
    tenant_id: str
    user_id: str  # "" when unattended
    thread_id: str
    trace_id: str
    usage: Usage = field(default_factory=Usage)
    step: int = 0
    # Set by run_turn. Middleware calls ctx.emit(event) to put an event on the turn's stream.
    emit: Callable[[dict[str, Any]], None] = field(default=lambda event: None, repr=False)

    def span(self, name: str, started: float, **attrs: Any) -> None:
        """One line per model call or tool call: enough to rebuild a trace."""
        trace_log.append(
            {
                "trace_id": self.trace_id,
                "thread_id": self.thread_id,
                "agent": self.agent_id,
                "tenant": self.tenant_id,
                "span": name,
                "ms": int((time.time() - started) * 1000),
                **attrs,
            }
        )
