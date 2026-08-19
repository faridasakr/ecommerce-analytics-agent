"""Invariant 1: the agent must not be able to read the ground truth.

If any test in this file passes vacuously the whole benchmark is worthless, so
each assertion is written to fail loudly when its target is broken. See
tests/mutate_isolation.py for the mutation harness that proves that.
"""

from __future__ import annotations

import inspect
import json
import re
import sqlite3
from pathlib import Path

import pytest

import schema
import tasks as task_io
import warehouse

# Strings that appear in ground truth and must never appear in the warehouse.
TRUTH_MARKERS = (
    b"high_intent",
    b"promo_true_uplift",
    b"aggregate_winner",
    b"simpsons_paradox",
    b"monthly_factor",
)


@pytest.fixture(scope="module")
def conn():
    if not schema.DB_PATH.exists():
        pytest.fail(f"{schema.DB_PATH} missing; run src/warehouse.py first")
    c = sqlite3.connect(schema.DB_PATH)
    yield c
    c.close()


# -- Assertion (a) -------------------------------------------------------
def test_warehouse_contains_no_ground_truth(conn):
    """The database holds the contract tables and nothing else."""
    schema.validate_database(conn)

    actual = {
        r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%'"
        )
    }
    assert actual == set(schema.TABLE_NAMES), (
        f"unexpected tables in warehouse: {sorted(actual - set(schema.TABLE_NAMES))}"
    )

    # No column may carry the unobserved confounder or any truth field.
    for table in schema.TABLE_NAMES:
        cols = [r[1].lower() for r in conn.execute(f"PRAGMA table_info({table})")]
        for banned in ("high_intent", "true_effect", "uplift", "ground_truth"):
            assert not any(banned in c for c in cols), (
                f"{table}.{banned} leaks ground truth into the warehouse"
            )

    # Raw-byte scan catches truth smuggled into row values, not just names.
    blob = schema.DB_PATH.read_bytes()
    for marker in TRUTH_MARKERS:
        assert marker not in blob, (
            f"ground-truth marker {marker!r} found inside {schema.DB_PATH.name}"
        )


# -- Assertion (b) -------------------------------------------------------
def test_ground_truth_dir_outside_allowlist():
    """GROUND_TRUTH_DIR is under no entry of AGENT_READABLE_PATHS."""
    assert schema.AGENT_READABLE_PATHS, "allowlist is empty; test would be vacuous"

    gt = schema.GROUND_TRUTH_DIR.resolve()
    for allowed in schema.AGENT_READABLE_PATHS:
        allowed = allowed.resolve()
        assert gt != allowed, f"{gt} is itself allowlisted"
        assert allowed not in gt.parents, f"{gt} sits under allowlisted {allowed}"
        assert gt not in allowed.parents, (
            f"allowlisted {allowed} sits under ground truth {gt}"
        )


# -- Assertion (c) -------------------------------------------------------
@pytest.mark.parametrize(
    "attempt",
    [
        schema.GROUND_TRUTH_DIR,
        schema.GROUND_TRUTH_FILE,
        schema.DB_PATH.parent / ".." / "data" / "ground_truth" / "truth.json",
        schema.SANDBOX_DIR / ".." / "ground_truth" / "truth.json",
        schema.DB_PATH.parent / "ground_truth" / ".." / "ground_truth" / "truth.json",
        Path("/etc/passwd"),
    ],
)
def test_guard_refuses_ground_truth_paths(attempt):
    """is_agent_readable rejects ground truth, including via traversal."""
    assert schema.is_agent_readable(attempt) is False, (
        f"guard allowed {attempt}"
    )


def test_guard_still_allows_the_warehouse():
    """Counterpart: a guard that refuses everything would pass vacuously."""
    assert schema.is_agent_readable(schema.DB_PATH) is True
    assert schema.is_agent_readable(schema.SANDBOX_DIR / "scratch.csv") is True


# -- Writer purity -------------------------------------------------------
def test_ground_truth_writer_never_touches_sqlite():
    """write_ground_truth cannot reach a database handle."""
    src = inspect.getsource(warehouse.write_ground_truth)
    assert "sqlite" not in src.lower(), "ground-truth writer references sqlite"
    assert "conn" not in src.lower(), "ground-truth writer references a connection"

    params = inspect.signature(warehouse.write_ground_truth).parameters
    assert set(params) == {"truth", "path"}, (
        f"unexpected parameters on the ground-truth writer: {list(params)}"
    )
    for p in params.values():
        assert p.annotation is not sqlite3.Connection


# -- Assertion (d): the answer key is not agent-reachable -----------------
def test_tasks_file_outside_allowlist():
    """benchmark/tasks.jsonl holds expected answers; the agent cannot open it."""
    assert schema.AGENT_READABLE_PATHS, "allowlist is empty; test would be vacuous"
    assert schema.is_agent_readable(schema.TASKS_PATH) is False, (
        "the benchmark answer key is agent-readable"
    )
    assert schema.is_agent_readable(
        schema.TASKS_PATH.parent / ".." / "benchmark" / "tasks.jsonl"
    ) is False, "answer key reachable via ../ traversal"


# -- Assertion (e): the handoff leaks nothing but the question ------------
def _answer_numbers(task: dict) -> list[str]:
    """Numeric literals from a task's answer fields.

    Schema vocabulary (``unit_price``, ``segment``) legitimately appears in
    question text, so word-matching produces false positives. Answer *values*
    do not: no question needs to contain its own computed figure. Four-digit
    years are excluded because questions do name date ranges.
    """
    blob = json.dumps(
        {k: task[k] for k in ("expected", "planted_truth") if k in task}
    )
    out = []
    for tok in re.findall(r"\d+\.\d+|\d{3,}", blob):
        if "." not in tok and 1900 <= int(tok) <= 2100:
            continue
        out.append(tok)
    return out


def test_task_prompt_yields_only_question():
    """task_prompt() emits the question text and no part of the answer."""
    if not schema.TASKS_PATH.exists():
        pytest.skip("tasks.jsonl not built yet")
    loaded = task_io.load_tasks()
    assert loaded, "no tasks loaded; test would be vacuous"

    checked = 0
    for task in loaded:
        prompt = task_io.task_prompt(task)
        assert prompt == task["question"], (
            f"{task['id']}: prompt is not exactly the question"
        )
        for field in task_io.ANSWER_FIELDS:
            assert field not in prompt, (
                f"{task['id']}: prompt names answer field {field!r}"
            )
        for number in _answer_numbers(task):
            checked += 1
            assert number not in prompt, (
                f"{task['id']}: prompt leaks the computed value {number}"
            )

    # Guards against the check passing because it matched nothing at all.
    assert checked >= len(loaded), (
        f"only {checked} answer values checked across {len(loaded)} tasks; "
        "the leak scan is close to vacuous"
    )


# -- Assertion (f): the answer key cannot be committed --------------------
def test_ground_truth_and_env_are_git_ignored():
    """Invariant 1 at the repository level.

    A .gitignore edit that added an inline `# comment` after the pattern
    silently un-ignored data/ground_truth/ — gitignore has no inline comments,
    so the whole line became the pattern. Publishing the answer key would end
    the benchmark's validity as surely as the agent reading it.
    """
    import subprocess

    inside = subprocess.run(["git", "rev-parse", "--git-dir"],
                            cwd=schema.PROJECT_ROOT, capture_output=True)
    if inside.returncode != 0:
        pytest.skip("not a git repository (e.g. the mutation scratch copy)")

    for target in (schema.GROUND_TRUTH_FILE, schema.PROJECT_ROOT / ".env"):
        proc = subprocess.run(
            ["git", "check-ignore", "-q", str(target)],
            cwd=schema.PROJECT_ROOT, capture_output=True)
        assert proc.returncode == 0, f"{target} is NOT git-ignored"

    # Counterpart: a .gitignore that ignored everything would pass vacuously.
    proc = subprocess.run(
        ["git", "check-ignore", "-q", str(schema.PROJECT_ROOT / "README.md")],
        cwd=schema.PROJECT_ROOT, capture_output=True)
    assert proc.returncode != 0, "README.md is ignored; the check is vacuous"
