# Agent platform sample

A thin but complete AI platform you can run on a laptop: an LLM gateway, an MCP
gateway with two tool servers, an agent harness, a chat UI, golden evals and
tracing. It runs with no API key, using a deterministic mock model, and can be
pointed at a real model with three environment variables.

It is a study project. Each part is small enough to read in one sitting, and
each one demonstrates one pattern for building agent platforms.

```
 browser ──► agent service :8000 ──► LLM gateway :8001 ──► mock | any OpenAI-compatible model
              (harness + UI)    └──► MCP gateway :8002 ──► CRM server :8011
                                                      └──► tickets server :8012
```

## Run it

Needs Python 3.10 or newer. Tested on 3.10 with the versions in `requirements.txt`.

```bash
cd agent-platform-sample
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps

python scripts/dev.py                # starts all five services; Ctrl+C stops them
```

Open http://127.0.0.1:8000/ and click a suggestion. (The page loads React from
cdnjs, so the browser needs internet access the first time.)

In a second terminal, with the virtualenv activated:

```bash
python -m pytest -q                              # 36 unit tests, no services needed
python -m aiplat.evals.run --save-baseline       # 12 golden cases against the running stack
python -m aiplat.agent.unattended                # a scheduled, read-only agent run
```

`make install`, `make up`, `make test`, `make evals`, `make job`, `make usage`
and `make audit` do the same on macOS and Linux.

Service logs and all ledgers are written under `data/`.

## Things to try

| Try this | What it shows | Where to look |
|---|---|---|
| "Upgrade customer Globex to pro", then Approve | A read runs at once; a write pauses for a structured approval | `aiplat/agent/harness.py` (`_approvals`) |
| "Close ticket T-2", then type "yes go ahead" | Typed text never approves; it dismisses the card | `aiplat/agent/run.py` (`_drive`) |
| Switch Account to `zenith`, "Look up customer Initech" | Tenant isolation: identity travels in signed headers, never in tool arguments | `aiplat/common/identity.py`, `aiplat/mcp_servers/_shared.py` |
| Reload the page mid-conversation | History is recorded events replayed through the same reducer | `ui/reducer.js` |
| Click "trace" under a reply | One span per model call and tool call, with cost | `aiplat/agent/middleware.py` (`StepTracer`) |
| `python -m aiplat.agent.unattended --prompt "Close ticket T-1"` | An unattended agent has no write tools at all | `config/mcp_policy.yaml` |
| `AGENT_MODEL=resilient python scripts/dev.py` | Route fallback: the first provider always fails, the second serves | `config/routes.yaml` |
| `curl -s localhost:8001/v1/usage` | Cost attribution per team and model | `aiplat/llm_gateway/app.py` |
| `curl -s "localhost:8002/audit?limit=5"` | Every tool call, allowed or denied, with argument shapes only | `aiplat/mcp_gateway/app.py` |
| Call a tool server directly on :8011 | Refused: servers trust only the gateway's signature | `tests/test_identity_and_policy.py` |

## What is in each part

**LLM gateway** (`aiplat/llm_gateway/`). One OpenAI-compatible endpoint. A key
maps to a team; callers name a route alias, not a model; the gateway tries each
target for the alias in order and falls back on provider errors. It enforces
requests per minute and a token budget per team, prices every request, and
keeps a usage ledger.

**MCP gateway** (`aiplat/mcp_gateway/`). The one door agents use to reach tools.
It authenticates the agent at the HTTP edge, drops the agent's key, signs the
identity it verified, and proxies to the tool servers under a namespace. Policy
is deny by default: a tool outside an agent's allow list is neither listed nor
callable, and a read-only agent cannot call a tool that is not annotated
read-only. Every call is audited.

**Tool servers** (`aiplat/mcp_servers/`). Two FastMCP servers on stateless
streamable HTTP. Each tool has annotations (`readOnlyHint`, `destructiveHint`),
a docstring written as instructions for the model, and returns short text for
the model plus a structured view for the UI.

**Agent harness** (`aiplat/agent/`). One stock `create_agent` loop with
behaviour layered on as middleware in seven named slots (`harness.py`, read
`SLOTS` first). Tool policy arrives as data from MCP annotations, so there is
no per-tool code in the harness. Per-run identity and counters live in a run
context that is never checkpointed.

**Events and UI** (`aiplat/agent/events.py`, `ui/`). The wire contract is one
versioned, validated event union sent as Server-Sent Events. The client is a
pure reducer plus a view registry; live streaming and history replay share the
reducer.

**Knowledge** (`aiplat/memory/`). A TF-IDF index over `knowledge/*.md` behind a
`search(query) -> passages` interface, exposed to the agent as a tool.

**Evals** (`aiplat/evals/`, `evals/`). Golden cases in YAML drive the real HTTP
API and check trajectory, approval behaviour, answer content and budgets. The
gate fails on pass rate, on any must-pass case, on a regression against the
stored baseline, and on latency or cost budgets.

## Use a real model

```bash
cp .env.example .env
# set OPENAI_API_KEY, and OPENAI_BASE_URL / OPENAI_MODEL if not OpenAI
# set AGENT_MODEL=real
python scripts/dev.py
```

Any OpenAI-compatible endpoint works. The `real` route falls back to the mock
if the provider fails. This path has not been exercised against a live
provider, because the project was built and tested offline.

## What the mock model means for the evals

The mock is a rule-based stand-in (`aiplat/llm_gateway/providers.py`,
`mock_reply`). It makes the platform runnable and the tests deterministic. With
it, the evals verify the *harness*: that writes pause, that a rejection is
final, that tenants are isolated, that budgets hold. They say nothing about
model quality. The prompt-injection case, for example, only becomes a real
test when `AGENT_MODEL=real`.

## Deliberately simplified

- **Auth to the agent service** is two headers the client states. A real system
  derives user and tenant from a verified session.
- **Secrets** are development constants in YAML.
- **State** is in-memory checkpoints plus JSONL files. Restarting the agent
  loses paused runs; the UI history survives.
- **Streaming** from the gateway replays a finished completion in chunks
  instead of passing a provider stream through.
- **The graph runs in a worker thread** through LangGraph's synchronous API,
  because async interrupts and token streaming need Python 3.11+. See the note
  at the top of `aiplat/agent/run.py`.
- **No stream resumption.** A dropped connection is recovered by reloading
  history.
- **Retrieval** is TF-IDF, not embeddings, and there is no per-document access
  control.
- **Observability** is JSONL spans, with no drift detection or alerting.

## Where to take it next

1. Persist checkpoints (SQLite or Postgres) and add event sequence numbers so a
   client can resume a stream.
2. Pass provider streams through the LLM gateway and add per-team model
   allow-lists.
3. Replace the stated-identity headers with signed tokens end to end, and give
   the MCP gateway OAuth to a real SaaS tool.
4. Add an LLM-judged outcome rubric to the evals and store results over time to
   alert on quality regression.
5. Swap TF-IDF for embeddings and add access control on retrieved passages.
6. Add a context budget and summarisation middleware in the `compaction` slot.
