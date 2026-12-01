"""The wire contract between the agent and any client.

One discriminated union, versioned. The client reduces these events into
state and renders from that state; history is the same events replayed.
Run `python -m aiplat.agent.events` to print the JSON Schema a client can
vendor and test against.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter

SCHEMA_VERSION = 1


class _Event(BaseModel):
    schema_version: int = SCHEMA_VERSION


class RunStarted(_Event):
    type: Literal["run_started"] = "run_started"
    thread_id: str
    trace_id: str
    agent_id: str


class UserMessage(_Event):
    """Recorded so a replayed history can redraw the user's side too."""

    type: Literal["user_message"] = "user_message"
    text: str


class TextDelta(_Event):
    type: Literal["text_delta"] = "text_delta"
    text: str


class StepStarted(_Event):
    type: Literal["step_started"] = "step_started"
    step: int


class StepFinished(_Event):
    type: Literal["step_finished"] = "step_finished"
    step: int
    outcome: Literal["calls", "answer", "failed"]
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


class ToolStarted(_Event):
    type: Literal["tool_started"] = "tool_started"
    call_id: str
    tool: str
    title: str
    read_only: bool


class View(BaseModel):
    type: str
    props: dict[str, Any] = Field(default_factory=dict)


class ToolFinished(_Event):
    type: Literal["tool_finished"] = "tool_finished"
    call_id: str
    ok: bool
    summary: str = ""
    views: list[View] = Field(default_factory=list)
    ms: int = 0


class PendingAction(BaseModel):
    tool: str
    args: dict[str, Any]
    description: str = ""


class QuestionAsked(_Event):
    """The run is paused. Only a structured decision resumes it; typed text never approves."""

    type: Literal["question_asked"] = "question_asked"
    kind: Literal["approval"] = "approval"
    actions: list[PendingAction]
    allowed: list[Literal["approve", "reject"]] = ["approve", "reject"]


class Usage(BaseModel):
    model_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class RunCompleted(_Event):
    type: Literal["run_completed"] = "run_completed"
    status: Literal["completed", "input_required"]
    usage: Usage
    trace_id: str
    ms: int


class RunFailed(_Event):
    type: Literal["run_failed"] = "run_failed"
    code: str
    message: str
    trace_id: str = ""


AgentEvent = Annotated[
    Union[
        RunStarted,
        UserMessage,
        TextDelta,
        StepStarted,
        StepFinished,
        ToolStarted,
        ToolFinished,
        QuestionAsked,
        RunCompleted,
        RunFailed,
    ],
    Field(discriminator="type"),
]
event_adapter: TypeAdapter[AgentEvent] = TypeAdapter(AgentEvent)


def validated(event: Any) -> dict[str, Any]:
    """Every event leaves through here, so nothing off-contract reaches a client."""
    return event_adapter.validate_python(event if isinstance(event, dict) else event.model_dump()).model_dump()


if __name__ == "__main__":
    print(json.dumps(event_adapter.json_schema(), indent=2))
