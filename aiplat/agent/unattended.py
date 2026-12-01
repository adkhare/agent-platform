"""Run an agent with no human present, as a scheduled job would.

    python -m aiplat.agent.unattended
    python -m aiplat.agent.unattended --prompt "Close ticket T-1"     # refused: read-only agent

What changes when nobody is there to approve:

* the job has its own identity (`nightly-digest`) and its own keys, so its tool
  calls and its model spend are attributed to it and not to a person
* the MCP gateway gives that identity read-only tools, so a write is impossible
  rather than merely discouraged
* any tool that would need approval is dropped before the agent is built
"""

from __future__ import annotations

import argparse
import asyncio
import uuid

from aiplat.agent.context import RunContext
from aiplat.agent.harness import build_agent, chat_model
from aiplat.agent.run import run_turn
from aiplat.agent.tools import discover_mcp_tools, search_knowledge

AGENT_ID = "nightly-digest"
MCP_KEY = "dev-digest-agent-key"
LLM_KEY = "dev-jobs-llm-key"


async def main(prompt: str, tenant: str) -> int:
    tools = [*await discover_mcp_tools(AGENT_ID, MCP_KEY), search_knowledge]
    tools = [t for t in tools if not (t.metadata or {}).get("needs_approval")]
    agent = build_agent(tools, model=chat_model(llm_key=LLM_KEY))
    print(f"agent={AGENT_ID} tenant={tenant} tools={[t.name for t in tools]}\n")

    ctx = RunContext(agent_id=AGENT_ID, agent_key=MCP_KEY, tenant_id=tenant, user_id="", thread_id=f"job-{uuid.uuid4().hex[:8]}", trace_id=uuid.uuid4().hex)
    failed = False
    async for event in run_turn(agent, ctx, message=prompt):
        kind = event["type"]
        if kind == "text_delta":
            print(event["text"], end="", flush=True)
        elif kind == "tool_started":
            print(f"[tool] {event['tool']}")
        elif kind == "run_completed":
            u = event["usage"]
            print(f"\n\n{event['status']}: {u['model_calls']} model calls, {u['tool_calls']} tool calls, ${u['cost_usd']:.6f}, trace {event['trace_id']}")
        elif kind == "run_failed":
            failed = True
            print(f"\nFAILED {event['code']}: {event['message']} (trace {event['trace_id']})")
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Summarise the open tickets")
    parser.add_argument("--tenant", default="acme")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.prompt, args.tenant)))
