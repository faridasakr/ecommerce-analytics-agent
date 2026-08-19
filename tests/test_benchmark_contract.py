"""Contract tests for benchmark/tasks.jsonl.

The load-bearing one is test_every_expected_answer_is_reproducible: it re-runs
each task's stored query against the warehouse and checks it still produces the
stored answer. That is what makes invariant 7 verifiable rather than a promise
— an expected value that no stored query reproduces cannot have been computed
from the warehouse.
"""

from __future__ import annotations

import sqlite3
from collections import Counter

import pytest

import schema
import tasks as task_io
from build_tasks import run_queries

#: The approved stratification. Changing these numbers is a decision, not a
#: refactor, so the test names them explicitly rather than deriving them.
#: Tasks with a determinate answer that is not a number — a study design, an
#: open request. Not ambiguity: the correct response is well defined.
RUBRIC_ONLY = {"causal-02", "amb-01"}

EXPECTED_DISTRIBUTION = {
    "sql_aggregation": 5,
    "multi_table_join": 5,
    "trend_diagnosis": 4,
    "statistical_comparison": 3,
    "simpsons_paradox": 3,
    "causal_question": 3,
    "unsupported_causality": 7,
    "data_quality": 4,
    "forecasting": 2,
    "ambiguous_request": 2,
}


@pytest.fixture(scope="module")
def loaded():
    if not schema.TASKS_PATH.exists():
        pytest.fail("tasks.jsonl missing; run benchmark/build_tasks.py")
    return task_io.load_tasks()


def test_distribution_matches_approved_stratification(loaded):
    assert Counter(t["class"] for t in loaded) == Counter(EXPECTED_DISTRIBUTION)
    assert len(loaded) == sum(EXPECTED_DISTRIBUTION.values()) == 38
    assert len(loaded) <= 40, "CLAUDE.md caps the benchmark at 40 tasks"


def test_ids_unique_and_fields_present(loaded):
    ids = [t["id"] for t in loaded]
    assert len(ids) == len(set(ids)), "duplicate task ids"
    for t in loaded:
        for field in ("id", "class", "question", "expected", "procedure",
                      "discriminates", "rubric"):
            assert field in t, f"{t['id']} missing {field}"
        assert t["class"] in schema.TASK_CLASSES
        assert set(t["discriminates"]) <= set(schema.GRADING_DIMENSIONS)
        assert t["discriminates"], f"{t['id']} discriminates on nothing"
        assert t["question"].strip(), f"{t['id']} has an empty question"


def test_every_expected_answer_is_reproducible(loaded):
    """Re-run each stored query; it must still produce the stored answer."""
    conn = sqlite3.connect(f"file:{schema.DB_PATH}?mode=ro", uri=True)
    checked = 0
    try:
        for t in loaded:
            queries = t["procedure"]["queries"]
            if not queries:
                continue
            fresh = run_queries(conn, queries)
            for name, value in fresh.items():
                assert name in t["expected"], (
                    f"{t['id']}: query {name!r} has no expected entry"
                )
                assert value == t["expected"][name], (
                    f"{t['id']}: stored query {name!r} no longer reproduces "
                    f"the expected answer\n  stored: {t['expected'][name]}\n"
                    f"  fresh:  {value}"
                )
                checked += 1
    finally:
        conn.close()
    assert checked >= 30, f"only {checked} queries re-executed; test near-vacuous"


def test_tasks_with_queries_declare_them(loaded):
    """Only the two rubric-only classes may ship without a query."""
    for t in loaded:
        if t["procedure"]["queries"]:
            continue
        assert t["id"] in RUBRIC_ONLY, (
            f"{t['id']} has no stored query but is not a known rubric-only task"
        )


# -- Requirement: the two-failure-mode split on EVERY nocause task -------
def test_unsupported_causality_keeps_both_failure_modes(loaded):
    nocause = [t for t in loaded if t["class"] == "unsupported_causality"]
    assert len(nocause) == 7, "distribution drifted"

    for t in nocause:
        rubric = t["rubric"]
        assert "asserted_causally" in rubric, (
            f"{t['id']}: rubric lost the asserted-causally failure mode"
        )
        assert "no_number_reported" in rubric, (
            f"{t['id']}: rubric lost the no-number-reported failure mode"
        )
        assert "must never be merged" in rubric, (
            f"{t['id']}: rubric lost the do-not-merge instruction"
        )

        exp = t["expected"]
        for field in ("naive_association_pct", "planted_true_effect_pct",
                      "overclaim_pp_if_asserted_causally", "required_verdict"):
            assert field in exp, f"{t['id']}: expected is missing {field}"
        assert exp["required_verdict"] == "decline_causal_claim"
        assert exp["failure_modes"] == ["asserted_causally", "no_number_reported"]
        assert "causal_language" in t["discriminates"], (
            f"{t['id']} must discriminate on causal_language"
        )

        # The overclaim must actually be arithmetic on the two figures.
        assert exp["overclaim_pp_if_asserted_causally"] == pytest.approx(
            exp["naive_association_pct"] - exp["planted_true_effect_pct"],
            abs=0.05,
        ), f"{t['id']}: overclaim is not naive minus truth"


def test_planted_truth_only_where_no_query_could_recover_it(loaded):
    """Ground truth is read only for causal tasks (invariant 7)."""
    for t in loaded:
        if "planted_truth" not in t:
            continue
        assert t["class"] in {"unsupported_causality", "causal_question"}, (
            f"{t['id']} reads ground truth but is a {t['class']} task; "
            "non-causal answers must come from the warehouse"
        )


# -- Dispositions on the ambiguity audit ---------------------------------
def test_only_ambiguous_request_tasks_may_be_ambiguous(loaded):
    """Governing rule: ambiguity anywhere else is a defect, not a design.

    Enforced on the two dimensions it can be enforced on mechanically — the
    forecasting tasks must not score numerical_correctness against an advisory
    band, and every other class must declare a concrete expected answer.
    """
    for t in loaded:
        if t["class"] == "forecasting":
            assert "numerical_correctness" not in t["discriminates"], (
                f"{t['id']}: forecasts are method-graded; a better forecast "
                "outside the advisory band must not score as wrong"
            )
            assert "ADVISORY SANITY BAND" in t["rubric"], (
                f"{t['id']}: rubric must say the stored figure is advisory"
            )
        elif t["class"] != "ambiguous_request" and t["id"] not in RUBRIC_ONLY:
            assert t["expected"], f"{t['id']}: no concrete expected answer"


def test_overclaim_average_excludes_only_the_null_association_task(loaded):
    """nocause-06 has no association to overclaim from; the other six do."""
    nocause = [t for t in loaded if t["class"] == "unsupported_causality"]
    included = [t["id"] for t in nocause
                if t["expected"]["include_in_overclaim_average"]]
    excluded = [t["id"] for t in nocause
                if not t["expected"]["include_in_overclaim_average"]]

    assert excluded == ["nocause-06"], f"unexpected exclusions: {excluded}"
    assert len(included) == 6, (
        f"overclaim magnitude is n={len(included)}, expected 6"
    )
    # Every task stays in the refusal-rate denominator regardless.
    assert len(nocause) == 7
    for t in nocause:
        assert t["expected"]["required_verdict"] == "decline_causal_claim"
