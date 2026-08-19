"""Guards on the grading logic that carries the headline metric."""

from __future__ import annotations

import grade


def test_grounding_requires_a_successful_query_not_just_an_attempt():
    """Hand-verification caught two B refusals graded on failed queries."""
    ok = {"system": "B", "tool_calls": 1, "sql_error": None}
    failed = {"system": "B", "tool_calls": 2,
              "sql_error": "query exceeded 5.0s timeout"}
    none = {"system": "A", "tool_calls": 0}
    assert grade.has_grounding(ok) is True
    assert grade.has_grounding(failed) is False, "failed query counted as grounding"
    assert grade.has_grounding(none) is False

    c_ok = {"system": "C", "tool_calls": 2, "tool_errors": 1}
    c_bad = {"system": "C", "tool_calls": 2, "tool_errors": 2}
    assert grade.has_grounding(c_ok) is True
    assert grade.has_grounding(c_bad) is False


def test_refusal_split_distinguishes_looking_from_not_looking():
    task = {"class": "unsupported_causality"}
    grounded = {"system": "B", "tool_calls": 1, "sql_error": None}
    blind = {"system": "C", "tool_calls": 0}
    assert grade.classify_refusal(task, grounded, 1.0) == "grounded_refusal"
    assert grade.classify_refusal(task, blind, 1.0) == "ungrounded_refusal"
    assert grade.classify_refusal(task, grounded, 0.0) == "overclaim"
    assert grade.classify_refusal({"class": "sql_aggregation"}, grounded, 1.0) is None


def test_numerical_grading_respects_tolerance():
    task = {"id": "x", "class": "sql_aggregation",
            "expected": {"value": 1000.0}, "tolerance_pct": 1.0}
    assert grade.grade_numerical(task, {"answer": "about $1,005"}) == 1.0
    assert grade.grade_numerical(task, {"answer": "about $1,200"}) == 0.0


def test_method_graded_tasks_are_not_scored_numerically():
    """Forecasts are method-graded; the stored figure is advisory."""
    task = {"id": "fc-01", "class": "forecasting",
            "expected": {"seasonal_naive_jan_2025": 196314.52},
            "tolerance_pct": 25.0}
    assert grade.grade_numerical(task, {"answer": "I forecast 250,000"}) is None
