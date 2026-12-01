/*
 * The whole client-side model of a conversation: one pure function.
 *
 *   state = reduce(state, event)
 *
 * Live streaming and history replay both go through it, so a reloaded thread
 * renders exactly like a live one. It has no DOM or network code, which is why
 * tests/test_reducer.mjs can run it under Node against recorded events.
 *
 * Unknown event types are kept on the turn (turn.unknown) instead of dropped,
 * so an older client survives a newer server.
 */
(function (root) {
  const initial = () => ({ turns: [], busy: false });

  const newTurn = () => ({
    user: null, text: "", steps: [], question: null, status: "running",
    usage: null, traceId: null, error: null, unknown: [],
  });

  function reduce(state, event) {
    const turns = state.turns.slice();
    const last = () => turns[turns.length - 1];
    const patch = (fields) => { turns[turns.length - 1] = { ...last(), ...fields }; };

    switch (event.type) {
      case "run_started":
        turns.push({ ...newTurn(), traceId: event.trace_id });
        return { turns, busy: true };
      case "user_message":
        patch({ user: event.text });
        return { ...state, turns };
      case "text_delta":
        patch({ text: last().text + event.text });
        return { ...state, turns };
      case "tool_started":
        patch({ steps: [...last().steps, { callId: event.call_id, tool: event.tool, title: event.title, readOnly: event.read_only, status: "running", views: [] }] });
        return { ...state, turns };
      case "tool_finished":
        patch({ steps: last().steps.map((s) => s.callId === event.call_id
          ? { ...s, status: event.ok ? "done" : "failed", summary: event.summary, views: event.views || [], ms: event.ms } : s) });
        return { ...state, turns };
      case "question_asked":
        patch({ question: { actions: event.actions, allowed: event.allowed, answered: null } });
        return { ...state, turns };
      case "run_completed":
        patch({ status: event.status === "input_required" ? "waiting" : "done", usage: event.usage, traceId: event.trace_id });
        return { turns, busy: false };
      case "run_failed":
        patch({ status: "failed", error: { code: event.code, message: event.message }, traceId: event.trace_id || last().traceId });
        return { turns, busy: false };
      case "step_started":
      case "step_finished":
        return state; // model steps are visible in the trace; the chat shows tools
      default:
        if (!turns.length) return state;
        patch({ unknown: [...last().unknown, event] });
        return { ...state, turns };
    }
  }

  /* A decision answers the newest open question. Applied optimistically on click. */
  function answer(state, decision) {
    const turns = state.turns.slice();
    for (let i = turns.length - 1; i >= 0; i--) {
      const q = turns[i].question;
      if (q && !q.answered) { turns[i] = { ...turns[i], question: { ...q, answered: decision }, status: "done" }; break; }
    }
    return { ...state, turns };
  }

  /* When history is replayed, a question followed by another run was already settled. */
  function settleReplayed(state) {
    const turns = state.turns.map((t, i) =>
      t.question && !t.question.answered && i < state.turns.length - 1
        ? { ...t, status: "done", question: { ...t.question, answered: state.turns[i + 1].user === null ? "answered" : "dismissed" } }
        : t);
    return { ...state, turns };
  }

  const replay = (events) => settleReplayed(events.reduce(reduce, initial()));

  /* Split a text/event-stream buffer into complete `data:` payloads plus the unfinished tail. */
  function parseSse(buffer) {
    const lines = buffer.split("\n");
    const rest = lines.pop();
    const events = [];
    for (const line of lines) {
      const clean = line.endsWith("\r") ? line.slice(0, -1) : line;
      if (clean.startsWith("data:")) {
        const data = clean.slice(5).trim();
        if (data) events.push(JSON.parse(data));
      }
    }
    return { events, rest };
  }

  const api = { initial, reduce, answer, replay, parseSse };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Conversation = api;
})(typeof window !== "undefined" ? window : globalThis);
