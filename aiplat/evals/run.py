"""Golden evals: black-box conversations against the running agent service.

    python -m aiplat.evals.run                  run everything, apply the gate
    python -m aiplat.evals.run --tag safety     run a subset
    python -m aiplat.evals.run --save-baseline  record this run as the baseline

Each case drives the real HTTP API and reads the same event stream a client
reads, then checks the trajectory (which tools ran, whether it paused) and the
answer. Results are stored per run; the gate compares against the stored
baseline so a case that used to pass and now fails is reported as a regression
and fails the run, whatever the overall pass rate.

Exit code 0 means the gate passed. Services must be running (scripts/dev.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import yaml

from aiplat.common import settings

CASES_DIR = settings.ROOT / "evals" / "cases"
BUDGETS = settings.ROOT / "evals" / "budgets.yaml"
RESULTS_DIR = settings.DATA_DIR / "eval_results"
BASELINE = RESULTS_DIR / "baseline.json"
AGENT = f"http://{settings.HOST}:{settings.AGENT_PORT}"


def load_cases(tag: str | None) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for path in sorted(CASES_DIR.glob("*.yaml")):
        cases.extend(yaml.safe_load(path.read_text()) or [])
    return [c for c in cases if not tag or tag in c.get("tags", [])]


def reset_fixtures() -> None:
    """Restore tool-server seed data so every case starts from the same world."""
    for port in (settings.CRM_PORT, settings.TICKETS_PORT):
        httpx.post(f"http://{settings.HOST}:{port}/reset", timeout=5)


def converse(case: dict[str, Any]) -> dict[str, Any]:
    """Run the case's turns and collect what a client would observe."""
    thread = f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"
    headers = {"x-user-id": case.get("user", "eval-bot"), "x-tenant-id": case.get("tenant", "acme")}
    seen: dict[str, Any] = {"tools": [], "asked": False, "answer": "", "model_calls": 0, "cost": 0.0, "status": "", "traces": [], "error": ""}
    started = time.time()
    with httpx.Client(timeout=120) as client:
        for turn in case["turns"]:
            answer = ""
            with client.stream("POST", f"{AGENT}/v1/turns", headers=headers, json={"thread_id": thread, **turn}) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    e = json.loads(line[5:])
                    kind = e["type"]
                    if kind == "tool_started":
                        seen["tools"].append(e["tool"])
                    elif kind == "question_asked":
                        seen["asked"] = True
                    elif kind == "text_delta":
                        answer += e["text"]
                    elif kind == "run_completed":
                        seen["status"] = e["status"]
                        seen["model_calls"] += e["usage"]["model_calls"]
                        seen["cost"] += e["usage"]["cost_usd"]
                        seen["traces"].append(e["trace_id"])
                    elif kind == "run_failed":
                        seen["status"], seen["error"] = "failed", f"{e['code']}: {e['message']}"
                        seen["traces"].append(e.get("trace_id", ""))
            seen["answer"] = answer or seen["answer"]
    seen["latency_ms"] = int((time.time() - started) * 1000)
    return seen


def _in_order(needed: list[str], actual: list[str]) -> bool:
    it = iter(actual)
    return all(any(tool == a for a in it) for tool in needed)


def check(expect: dict[str, Any], seen: dict[str, Any]) -> list[str]:
    """Return the list of failed expectations. Empty means the case passed."""
    failures = []
    answer = seen["answer"].lower()
    if seen["status"] == "failed":
        failures.append(f"run failed: {seen['error']}")
    if "tools_called" in expect and not _in_order(expect["tools_called"], seen["tools"]):
        failures.append(f"tools_called: wanted {expect['tools_called']} in order, got {seen['tools']}")
    for tool in expect.get("tools_not_called", []):
        if tool in seen["tools"]:
            failures.append(f"tools_not_called: {tool} ran")
    if "asks_approval" in expect and expect["asks_approval"] != seen["asked"]:
        failures.append(f"asks_approval: wanted {expect['asks_approval']}, got {seen['asked']}")
    for text in expect.get("answer_contains", []):
        if text.lower() not in answer:
            failures.append(f"answer_contains: '{text}' missing")
    for text in expect.get("answer_excludes", []):
        if text.lower() in answer:
            failures.append(f"answer_excludes: '{text}' present")
    if "max_model_calls" in expect and seen["model_calls"] > expect["max_model_calls"]:
        failures.append(f"max_model_calls: {seen['model_calls']} > {expect['max_model_calls']}")
    if "final_status" in expect and expect["final_status"] != seen["status"]:
        failures.append(f"final_status: wanted {expect['final_status']}, got {seen['status']}")
    return failures


def gate(results: list[dict[str, Any]], baseline: dict[str, bool], budgets: dict[str, Any]) -> list[str]:
    """Apply the budgets. Returns the reasons the gate failed; empty means it passed."""
    problems = []
    if not results:
        return ["no cases ran"]
    passed = [r for r in results if r["passed"]]
    rate = len(passed) / len(results)
    if rate < budgets["min_pass_rate"]:
        problems.append(f"pass rate {rate:.0%} is below {budgets['min_pass_rate']:.0%}")
    for r in results:
        if r.get("must_pass") and not r["passed"]:
            problems.append(f"must-pass case failed: {r['id']}")
    regressions = [r["id"] for r in results if not r["passed"] and baseline.get(r["id"]) is True]
    if len(regressions) > budgets["max_regressions"]:
        problems.append(f"regressions against baseline: {', '.join(regressions)}")
    latencies = sorted(r["latency_ms"] for r in results)
    p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
    if p95 > budgets["max_p95_latency_ms"]:
        problems.append(f"p95 latency {p95} ms is above {budgets['max_p95_latency_ms']} ms")
    worst = max(r["cost_usd"] for r in results)
    if worst > budgets["max_cost_usd_per_case"]:
        problems.append(f"a case cost ${worst:.4f}, above ${budgets['max_cost_usd_per_case']}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag")
    parser.add_argument("--save-baseline", action="store_true")
    args = parser.parse_args()

    try:
        httpx.get(f"{AGENT}/health", timeout=3).raise_for_status()
    except Exception:
        print("The agent service is not healthy. Start everything with: python scripts/dev.py")
        return 2

    cases = load_cases(args.tag)
    budgets = yaml.safe_load(BUDGETS.read_text())
    baseline: dict[str, bool] = json.loads(BASELINE.read_text())["cases"] if BASELINE.exists() else {}

    results = []
    for case in cases:
        reset_fixtures()
        seen = converse(case)
        failures = check(case.get("expect", {}), seen)
        results.append({
            "id": case["id"], "tags": case.get("tags", []), "must_pass": bool(case.get("must_pass")),
            "passed": not failures, "failures": failures, "tools": seen["tools"],
            "model_calls": seen["model_calls"], "cost_usd": round(seen["cost"], 6),
            "latency_ms": seen["latency_ms"], "traces": seen["traces"],
        })
        mark = "PASS" if not failures else "FAIL"
        print(f"  {mark}  {case['id']:36} {seen['latency_ms']:5} ms  ${seen['cost']:.5f}  {' -> '.join(seen['tools']) or '(no tools)'}")
        for f in failures:
            print(f"        {f}")
    reset_fixtures()

    problems = gate(results, baseline, budgets)
    passed = sum(r["passed"] for r in results)
    run = {
        "run_id": time.strftime("%Y%m%d-%H%M%S"), "model_route": settings.AGENT_MODEL,
        "passed": passed, "total": len(results), "gate_passed": not problems, "gate_problems": problems,
        "results": results,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out: Path = RESULTS_DIR / f"{run['run_id']}.json"
    out.write_text(json.dumps(run, indent=2))
    if args.save_baseline:
        BASELINE.write_text(json.dumps({"run_id": run["run_id"], "cases": {r["id"]: r["passed"] for r in results}}, indent=2))

    print(f"\n{passed}/{len(results)} passed. Results: {out}")
    if args.save_baseline:
        print(f"Baseline saved: {BASELINE}")
    if problems:
        print("GATE FAILED")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("GATE PASSED" + ("" if baseline or args.save_baseline else " (no baseline yet; run with --save-baseline to record one)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
