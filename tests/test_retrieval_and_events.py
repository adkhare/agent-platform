import pytest
from pydantic import ValidationError

from aiplat.agent.events import TextDelta, event_adapter, validated
from aiplat.common import settings
from aiplat.memory.retrieval import KnowledgeIndex


def test_retrieval_finds_the_right_document():
    index = KnowledgeIndex(settings.KNOWLEDGE_DIR)
    hits = index.search("refund within how many days")
    assert hits and hits[0].source == "refunds.md"
    assert index.search("zzqx nothing") == []


def test_events_are_validated_on_the_way_out():
    assert validated(TextDelta(text="hi"))["type"] == "text_delta"
    with pytest.raises(ValidationError):
        validated({"type": "made_up_event"})
    with pytest.raises(ValidationError):
        validated({"type": "tool_finished", "call_id": "c1"})  # ok is required


def test_schema_lists_every_event_type():
    schema = event_adapter.json_schema()
    names = set(schema["discriminator"]["mapping"])
    assert {"run_started", "text_delta", "tool_started", "tool_finished", "question_asked", "run_completed", "run_failed"} <= names
