"""The app's data contract.

Declared in an importable module and tested, because on the companion project
three artefact changes broke the deployed app while every test stayed green.
If an artefact stops carrying a field the app reads, the test fails here
rather than the page failing in front of a visitor.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

COMPARISON_CSV = RESULTS / "comparison.csv"
GRADES_JSONL = RESULTS / "grades.jsonl"
MODEL_SLUG = "qwen3-14b.nothink2048"
SYSTEMS = ("A", "B", "C")

#: Columns the comparison tab reads.
COMPARISON_COLUMNS = (
    "system", "tasks", "numerical_correctness", "syntactic_validity",
    "data_selection", "method_selection", "conclusion_correctness",
    "causal_language", "refusal_rate_raw", "refusal_grounded",
    "refusal_ungrounded", "overclaim_rate", "nocause_n", "tools_per_task",
    "zero_tool_tasks", "llm_calls_per_task", "tokens_per_task",
    "total_tokens", "median_latency_s", "p95_latency_s",
)

#: Fields the trace tab reads from each system's results file.
TRACE_FIELDS = ("task_id", "task_class", "question", "answer", "latency_s",
                "total_tokens", "tool_calls")

#: Fields the trace tab reads from grades.jsonl.
GRADE_FIELDS = ("system", "task_id", "task_class", "tools_used",
                "conclusion_correctness", "causal_language", "refusal_class")


def system_path(system: str) -> Path:
    return RESULTS / f"system_{system.lower()}.{MODEL_SLUG}.jsonl"


def artefacts() -> list[Path]:
    return [COMPARISON_CSV, GRADES_JSONL] + [system_path(s) for s in SYSTEMS]


def fingerprint() -> str:
    """mtime+size of every artefact, for the cache key.

    st.cache_data keys on the decorated function's source, not on the files it
    reads, so a redeploy with new artefacts would otherwise serve stale data.
    """
    parts = []
    for p in artefacts():
        st_ = p.stat()
        parts.append(f"{p.name}:{int(st_.st_mtime)}:{st_.st_size}")
    return "|".join(parts)


def validate() -> None:
    """Raise if any artefact is missing or has lost a field the app reads."""
    for p in artefacts():
        if not p.exists():
            raise FileNotFoundError(f"missing artefact: {p}")

    with COMPARISON_CSV.open() as fh:
        header = next(csv.reader(fh))
    missing = [c for c in COMPARISON_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"comparison.csv missing columns: {missing}")

    first_grade = json.loads(GRADES_JSONL.read_text().splitlines()[0])
    missing = [f for f in GRADE_FIELDS if f not in first_grade]
    if missing:
        raise ValueError(f"grades.jsonl missing fields: {missing}")

    for s in SYSTEMS:
        row = json.loads(system_path(s).read_text().splitlines()[0])
        missing = [f for f in TRACE_FIELDS if f not in row]
        if missing:
            raise ValueError(f"system {s} results missing fields: {missing}")
