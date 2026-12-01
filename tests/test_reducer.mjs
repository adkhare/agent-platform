// Run with: node tests/test_reducer.mjs
// The UI's conversation model is a pure function, so it is tested without a browser.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const C = createRequire(import.meta.url)("../ui/reducer.js");

const ev = (type, rest = {}) => ({ schema_version: 1, type, ...rest });
const approvalTurn = [
  ev("run_started", { thread_id: "t", trace_id: "tr1", agent_id: "a" }),
  ev("user_message", { text: "Close ticket T-2" }),
  ev("step_started", { step: 1 }),
  ev("step_finished", { step: 1, outcome: "calls" }),
  ev("question_asked", { kind: "approval", actions: [{ tool: "tickets_close_ticket", args: { ticket_id: "T-2" } }], allowed: ["approve", "reject"] }),
  ev("run_completed", { status: "input_required", usage: { model_calls: 1, tool_calls: 0, input_tokens: 1, output_tokens: 1, cost_usd: 0 }, trace_id: "tr1", ms: 5 }),
];
const resumed = [
  ev("run_started", { thread_id: "t", trace_id: "tr2", agent_id: "a" }),
  ev("tool_started", { call_id: "c1", tool: "tickets_close_ticket", title: "Close ticket", read_only: false }),
  ev("tool_finished", { call_id: "c1", ok: true, summary: "Closed T-2", views: [{ type: "table", props: {} }], ms: 12 }),
  ev("text_delta", { text: "Done. " }),
  ev("text_delta", { text: "Closed T-2." }),
  ev("run_completed", { status: "completed", usage: { model_calls: 1, tool_calls: 1, input_tokens: 1, output_tokens: 1, cost_usd: 0.001 }, trace_id: "tr2", ms: 20 }),
];

// live: a paused turn waits, shows the question, and is not busy
let s = approvalTurn.reduce(C.reduce, C.initial());
assert.equal(s.busy, false);
assert.equal(s.turns[0].status, "waiting");
assert.equal(s.turns[0].question.answered, null);

// clicking is applied optimistically, then the resumed run streams in
s = C.answer(s, "approve");
assert.equal(s.turns[0].question.answered, "approve");
s = resumed.reduce(C.reduce, s);
assert.equal(s.turns[1].text, "Done. Closed T-2.");
assert.deepEqual(s.turns[1].steps.map((x) => [x.tool, x.status]), [["tickets_close_ticket", "done"]]);
assert.equal(s.turns[1].steps[0].views.length, 1);
assert.equal(s.turns[1].usage.cost_usd, 0.001);

// replay: the same events give the same text and steps, and the old question is settled
const r = C.replay([...approvalTurn, ...resumed]);
assert.equal(r.turns[1].text, s.turns[1].text);
assert.deepEqual(r.turns[1].steps, s.turns[1].steps);
assert.equal(r.turns[0].question.answered, "answered");

// replay of a thread that is still paused keeps the card open
assert.equal(C.replay(approvalTurn).turns[0].question.answered, null);

// a typed message after a pause marks the card dismissed on replay
const typed = [...approvalTurn, ev("run_started", { trace_id: "tr3" }), ev("user_message", { text: "yes" }), ev("run_completed", { status: "completed", usage: {}, trace_id: "tr3", ms: 1 })];
assert.equal(C.replay(typed).turns[0].question.answered, "dismissed");

// forward compatibility: an unknown event is kept, not dropped, and nothing throws
const u = [...approvalTurn.slice(0, 2), ev("brand_new_event", { x: 1 })].reduce(C.reduce, C.initial());
assert.equal(u.turns[0].unknown.length, 1);

// failure is terminal and clears busy
const f = [approvalTurn[0], ev("run_failed", { code: "X", message: "boom", trace_id: "tr1" })].reduce(C.reduce, C.initial());
assert.equal(f.busy, false);
assert.equal(f.turns[0].error.code, "X");

// the SSE parser keeps a partial frame for the next chunk
const p1 = C.parseSse('data: {"type":"text_delta","text":"a"}\n\ndata: {"type":"te');
assert.equal(p1.events.length, 1);
const p2 = C.parseSse(p1.rest + 'xt_delta","text":"b"}\r\n\n');
assert.equal(p2.events[0].text, "b");

console.log("reducer: all assertions passed");
