import json

from fastapi.testclient import TestClient

from aiplat.llm_gateway.app import app
from aiplat.llm_gateway.providers import mock_reply

client = TestClient(app)
SUPPORT = {"Authorization": "Bearer dev-support-llm-key"}
TOOLS = [{"type": "function", "function": {"name": n, "parameters": {}}} for n in ("crm_lookup_customer", "crm_update_customer_plan")]


def ask(model="default", headers=SUPPORT, **extra):
    body = {"model": model, "messages": [{"role": "user", "content": "Look up customer Initech"}], "tools": TOOLS, **extra}
    return client.post("/v1/chat/completions", headers=headers, json=body)


def test_unknown_key_is_refused():
    assert ask(headers={"Authorization": "Bearer nope"}).status_code == 401


def test_alias_is_routed_and_reported():
    r = ask()
    assert r.status_code == 200
    assert r.headers["x-served-by"] == "mock/mock-large"
    assert r.json()["model"] == "mock-large"


def test_fallback_when_first_target_fails():
    r = ask(model="resilient")
    assert r.status_code == 200
    assert r.headers["x-served-by"] == "mock/mock-large"


def test_unknown_route_is_a_404():
    assert ask(model="does-not-exist").status_code == 404


def test_budget_is_enforced_before_the_call():
    tiny = {"Authorization": "Bearer dev-tiny-llm-key"}
    big = {"model": "default", "messages": [{"role": "user", "content": "word " * 400}]}
    assert client.post("/v1/chat/completions", headers=tiny, json=big).status_code == 200
    r = client.post("/v1/chat/completions", headers=tiny, json=big)
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "budget_exhausted"


def test_cost_is_attributed_to_the_calling_team():
    before = client.get("/v1/usage").json()["teams"]
    ask()
    after = client.get("/v1/usage").json()["teams"]
    assert after["support"]["requests"] == before["support"]["requests"] + 1
    assert after["support"]["cost_usd"] > before["support"]["cost_usd"]
    assert after["platform-evals"] == before["platform-evals"]


def test_streaming_is_openai_shaped():
    r = ask(stream=True)
    chunks = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
    assert chunks[-1] == "[DONE]"
    parsed = [json.loads(c) for c in chunks[:-1]]
    assert parsed[-1]["usage"]["total_tokens"] > 0
    assert any(c["choices"] and c["choices"][0]["delta"].get("tool_calls") for c in parsed)


def test_mock_model_plans_two_steps_and_uses_the_looked_up_id():
    user = {"role": "user", "content": "Upgrade customer Initech to enterprise"}
    first = mock_reply([user], TOOLS)
    assert first["tool_calls"][0]["function"]["name"] == "crm_lookup_customer"
    history = [user, first, {"role": "tool", "content": '[{"id": "C-101", "name": "Initech"}]'}]
    second = mock_reply(history, TOOLS)
    assert json.loads(second["tool_calls"][0]["function"]["arguments"]) == {"customer_id": "C-101", "plan": "enterprise"}


def test_mock_model_says_so_when_a_tool_is_not_offered():
    reply = mock_reply([{"role": "user", "content": "Close ticket T-1"}], TOOLS)
    assert "not available" in reply["content"]
