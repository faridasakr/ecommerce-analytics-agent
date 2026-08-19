"""README figures must match results/comparison.csv.

CLAUDE.md practice, learned the hard way on the companion project: numbers in
the README get a consistency test against the artefacts. Prose does not, so
prose is audited by hand whenever results change.
"""

from __future__ import annotations

import csv
import re

import pytest

import schema

README = schema.PROJECT_ROOT / "README.md"
CSV = schema.PROJECT_ROOT / "results" / "comparison.csv"


@pytest.fixture(scope="module")
def rows():
    if not CSV.exists():
        pytest.skip("comparison.csv not built")
    return {r["system"][0]: r for r in csv.DictReader(CSV.open())}


@pytest.fixture(scope="module")
def text():
    return README.read_text()


NUMS = re.compile(r"\d+\.?\d*")


def _appears(text: str, value: float, tol: float = 0.005) -> bool:
    """Is *value* present in the README at any sane display rounding?

    String equality would fail on legitimate rounding (0.355 shown as 0.36)
    while still missing real drift. Numeric comparison with a tolerance
    catches drift without policing presentation.
    """
    return any(abs(float(m) - value) <= tol for m in NUMS.findall(text))


def test_refusal_split_matches_artefact(text, rows):
    """The headline claim: B grounds 71%, C grounds 29%."""
    checked = 0
    for s in ("B", "C"):
        for col in ("refusal_grounded", "refusal_ungrounded"):
            pct = float(rows[s][col]) * 100
            assert _appears(text, pct, tol=0.05), (
                f"{s} {col} = {pct:.1f}% not found in README")
            checked += 1
    assert checked == 4


def test_cost_ratios_match_artefact(text, rows):
    tok = int(rows["C"]["total_tokens"]) / int(rows["B"]["total_tokens"])
    lat = float(rows["C"]["p95_latency_s"]) / float(rows["B"]["p95_latency_s"])
    assert f"{tok:.1f}×" in text, f"token ratio {tok:.1f}x missing"
    assert f"{lat:.1f}×" in text, f"latency ratio {lat:.1f}x missing"


def test_headline_table_figures_match(text, rows):
    checked = 0
    for s in ("A", "B", "C"):
        for col in ("numerical_correctness", "conclusion_correctness"):
            v = float(rows[s][col])
            assert _appears(text, v), f"{s} {col} = {v} missing from README"
            checked += 1
        tok = f"{int(rows[s]['tokens_per_task']):,}"
        assert tok in text, f"{s} tokens_per_task = {tok} missing"
        checked += 1
    assert checked == 9


def test_nocause_denominator_is_stated(text, rows):
    n = int(rows["B"]["nocause_n"])
    assert f"n = {n}" in text, f"README must state the n={n} resolution limit"
    assert "14 pp" in text or "14pp" in text


def test_zero_tool_count_matches_grades(text):
    import json
    g = [json.loads(l) for l in (schema.PROJECT_ROOT / "results" / "grades.jsonl")
         .read_text().splitlines() if l.strip()]
    zero = sum(1 for r in g if r["system"] == "C" and r["tools_used"] == 0)
    total = sum(1 for r in g if r["system"] == "C")
    assert f"{zero} of {total}" in text, f"zero-tool count {zero} of {total} missing"
