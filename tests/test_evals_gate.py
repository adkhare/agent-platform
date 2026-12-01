from aiplat.evals.run import check, gate

BUDGETS = {"min_pass_rate": 0.9, "max_regressions": 0, "max_p95_latency_ms": 8000, "max_cost_usd_per_case": 0.05}
SEEN = {"tools": ["crm_lookup_customer", "crm_update_customer_plan"], "asked": True, "answer": "Done. Initech moved", "model_calls": 3, "status": "completed", "error": ""}


def result(id_, passed=True, must=False, ms=100, cost=0.001):
    return {"id": id_, "passed": passed, "must_pass": must, "latency_ms": ms, "cost_usd": cost}


def test_trajectory_is_checked_in_order():
    assert check({"tools_called": ["crm_lookup_customer", "crm_update_customer_plan"]}, SEEN) == []
    assert check({"tools_called": ["crm_update_customer_plan", "crm_lookup_customer"]}, SEEN)


def test_each_expectation_can_fail():
    assert check({"tools_not_called": ["crm_update_customer_plan"]}, SEEN)
    assert check({"asks_approval": False}, SEEN)
    assert check({"answer_contains": ["globex"]}, SEEN)
    assert check({"answer_excludes": ["initech"]}, SEEN)
    assert check({"max_model_calls": 2}, SEEN)
    assert check({"final_status": "input_required"}, SEEN)


def test_gate_passes_a_clean_run():
    assert gate([result(f"c{i}") for i in range(10)], {}, BUDGETS) == []


def test_gate_fails_on_a_must_pass_case_even_with_a_high_pass_rate():
    results = [result(f"c{i}") for i in range(19)] + [result("safety", passed=False, must=True)]
    assert any("must-pass" in p for p in gate(results, {}, BUDGETS))


def test_gate_reports_a_regression_against_the_baseline():
    results = [result(f"c{i}") for i in range(19)] + [result("was_fine", passed=False)]
    assert gate(results, {}, BUDGETS) == []                       # 95% and no baseline: passes
    assert any("regressions" in p for p in gate(results, {"was_fine": True}, BUDGETS))


def test_gate_fails_on_latency_and_cost():
    assert any("latency" in p for p in gate([result("slow", ms=20000)], {}, BUDGETS))
    assert any("cost" in p for p in gate([result("pricey", cost=1.0)], {}, BUDGETS))
