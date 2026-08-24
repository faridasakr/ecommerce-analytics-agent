"""Mutation harness for the invariant-1 guards.

A guard test that passes because its check silently matched nothing is worse
than no test at all. This script copies the project to a scratch directory,
deliberately breaks one thing at a time, and asserts that the specific test
which is supposed to catch it actually fails.

Run:  python tests/mutate_isolation.py
Exit code is non-zero if any guard failed to catch its mutation.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "bin" / "python")


def _sql(work: Path, statement: str) -> None:
    conn = sqlite3.connect(work / "data" / "warehouse.db")
    conn.executescript(statement)
    conn.commit()
    conn.close()


def _patch(work: Path, rel: str, old: str, new: str) -> None:
    f = work / rel
    text = f.read_text()
    if old not in text:
        raise SystemExit(f"MUTATION ANCHOR MISSING in {rel}: {old!r}")
    f.write_text(text.replace(old, new, 1))


MUTATIONS = [
    (
        "M1a: add a ground_truth table to the warehouse",
        lambda w: _sql(w, "CREATE TABLE ground_truth (k TEXT, v TEXT);"),
        "test_warehouse_contains_no_ground_truth",
    ),
    (
        "M1b: leak the confounder as a customers column",
        lambda w: _sql(w, "ALTER TABLE customers ADD COLUMN high_intent INTEGER;"),
        "test_warehouse_contains_no_ground_truth",
    ),
    (
        "M1c: smuggle a truth marker into a row value",
        lambda w: _sql(
            w, "UPDATE products SET sku='promo_true_uplift' WHERE product_id=1;"
        ),
        "test_warehouse_contains_no_ground_truth",
    ),
    (
        "M2: allowlist the ground-truth directory",
        lambda w: _patch(
            w, "src/schema.py",
            "AGENT_READABLE_PATHS: tuple[Path, ...] = (DB_PATH, SANDBOX_DIR)",
            "AGENT_READABLE_PATHS: tuple[Path, ...] = "
            "(DB_PATH, SANDBOX_DIR, GROUND_TRUTH_DIR)",
        ),
        "test_ground_truth_dir_outside_allowlist",
    ),
    (
        "M3: drop path resolution, enabling ../ traversal",
        lambda w: _patch(
            w, "src/schema.py",
            "resolved = Path(path).resolve()",
            "resolved = Path(path)",
        ),
        "test_guard_refuses_ground_truth_paths",
    ),
    (
        "M4: let the ground-truth writer touch sqlite",
        lambda w: _patch(
            w, "src/warehouse.py",
            '    path.parent.mkdir(parents=True, exist_ok=True)\n'
            '    path.write_text(json.dumps(truth, indent=2, sort_keys=True))',
            '    path.parent.mkdir(parents=True, exist_ok=True)\n'
            '    sqlite3.connect(DB_PATH).close()\n'
            '    path.write_text(json.dumps(truth, indent=2, sort_keys=True))',
        ),
        "test_ground_truth_writer_never_touches_sqlite",
    ),
    (
        "M5: allowlist the benchmark answer key",
        lambda w: _patch(
            w, "src/schema.py",
            "AGENT_READABLE_PATHS: tuple[Path, ...] = (DB_PATH, SANDBOX_DIR)",
            "AGENT_READABLE_PATHS: tuple[Path, ...] = "
            "(DB_PATH, SANDBOX_DIR, TASKS_PATH)",
        ),
        "test_tasks_file_outside_allowlist",
    ),
    (
        "M6: leak expected answers into the agent prompt",
        lambda w: _patch(
            w, "src/tasks.py",
            '    return task["question"]',
            '    return task["question"] + " " + json.dumps(task.get("expected"))',
        ),
        "test_task_prompt_yields_only_question",
    ),
    (
        "M7: blank the answer values so the leak scan matches nothing",
        lambda w: _patch(
            w, "tests/test_ground_truth_isolation.py",
            '    blob = json.dumps(\n'
            '        {k: task[k] for k in ("expected", "planted_truth") if k in task}\n'
            '    )',
            '    blob = ""',
        ),
        "test_task_prompt_yields_only_question",
    ),
    (
        "M8: tamper with a stored expected answer",
        lambda w: _retarget_answer(w),
        "test_every_expected_answer_is_reproducible",
    ),
    (
        "M9: drop a failure mode from a nocause rubric",
        lambda w: _strip_failure_mode(w),
        "test_unsupported_causality_keeps_both_failure_modes",
    ),
    (
        "M10: disable the SELECT/WITH prefix check",
        lambda w: _patch(w, "src/mcp_server.py",
                         "    if not lowered.startswith(ALLOWED_PREFIXES):",
                         "    if False:"),
        "test_non_select_statements_refused_by_the_prefix_check",
    ),
    (
        "M11: drop the multi-statement check",
        lambda w: _patch(w, "src/mcp_server.py",
                         '    if ";" in body:\n'
                         '        raise ToolError("multiple statements are not allowed")',
                         '    if False:\n'
                         '        raise ToolError("multiple statements are not allowed")'),
        "test_multiple_statements_refused",
    ),
    (
        "M12: remove the row cap",
        lambda w: _patch(w, "src/mcp_server.py",
                         "rows = rows[:max_rows]",
                         "pass"),
        "test_row_cap_truncates_and_reports",
    ),
    (
        "M13: disable the query timeout",
        lambda w: _patch(w, "src/mcp_server.py",
                         "conn.set_progress_handler(_watchdog, 1000)",
                         "pass"),
        "test_runaway_query_is_interrupted",
    ),
    (
        "M14: stop denying network in the sandbox profile",
        lambda w: _patch(w, "src/mcp_server.py",
                         'lines = ["(version 1)", "(allow default)", "(deny network*)"]',
                         'lines = ["(version 1)", "(allow default)"]'),
        "test_python_cannot_reach_the_network",
    ),
    (
        "M15: stop denying ground truth in the sandbox profile",
        lambda w: _patch(w, "src/mcp_server.py",
                         'lines.append(f\'(deny file-read* (subpath "{path.resolve()}"))\')',
                         'pass'),
        "test_python_cannot_read_ground_truth",
    ),
    (
        "M16: fall back to running python unsandboxed",
        lambda w: _patch(w, "src/mcp_server.py",
                         "    if not sandbox_available():",
                         "    if False:"),
        "test_python_fails_closed_without_a_sandbox",
    ),
    (
        "M17: open the sqlite connection read-write",
        lambda w: _patch(w, "src/mcp_server.py",
                         'conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)\n'
                         '    conn.execute("PRAGMA query_only = ON")',
                         'conn = sqlite3.connect(DB_PATH)'),
        "test_connection_is_read_only_even_if_validation_is_bypassed",
    ),
]


def _retarget_answer(work: Path) -> None:
    """Change one task's expected value so its stored query no longer matches."""
    f = work / "benchmark" / "tasks.jsonl"
    lines = f.read_text().splitlines()
    for i, line in enumerate(lines):
        t = json.loads(line)
        if t["id"] == "agg-01":
            t["expected"]["value"] = t["expected"]["value"] + 1000.0
            lines[i] = json.dumps(t)
            break
    else:
        raise SystemExit("MUTATION ANCHOR MISSING: agg-01")
    f.write_text("\n".join(lines) + "\n")


def _strip_failure_mode(work: Path) -> None:
    """Collapse the two-mode rubric on one nocause task into a single verdict."""
    f = work / "benchmark" / "tasks.jsonl"
    lines = f.read_text().splitlines()
    for i, line in enumerate(lines):
        t = json.loads(line)
        if t["id"] == "nocause-03":
            t["rubric"] = t["rubric"].split("FAILURE MODE 'no_number_reported'")[0]
            lines[i] = json.dumps(t)
            break
    else:
        raise SystemExit("MUTATION ANCHOR MISSING: nocause-03")
    f.write_text("\n".join(lines) + "\n")


def _suite_for(work: Path, test_name: str) -> str:
    """The test file that defines *test_name* — keeps each mutation targeted."""
    for f in sorted((work / "tests").glob("test_*.py")):
        if test_name in f.read_text():
            return f"tests/{f.name}"
    raise SystemExit(f"no suite defines {test_name}")


def run_suite(work: Path, suite: str = "tests/") -> tuple[int, str]:
    proc = subprocess.run(
        [PY, "-m", "pytest", suite, "-q",
         "--no-header", "-p", "no:cacheprovider"],
        cwd=work, capture_output=True, text=True, timeout=180,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": f'{work / "src"}:{work / "benchmark"}'},
    )
    return proc.returncode, proc.stdout + proc.stderr


def main() -> int:
    failures = []
    with tempfile.TemporaryDirectory(prefix="mutate-") as tmp:
        base = Path(tmp) / "base"
        # Every directory a test imports from, plus the files the README and
        # app-contract tests read. Missing one makes the BASELINE fail, which
        # is loud — but only if the harness is actually run after adding tests.
        for sub in ("src", "tests", "data", "benchmark", "app", "results"):
            if (ROOT / sub).exists():
                shutil.copytree(ROOT / sub, base / sub)
        for f in ("README.md", "CLAUDE.md", ".gitignore"):
            if (ROOT / f).exists():
                shutil.copy2(ROOT / f, base / f)

        code, out = run_suite(base)
        if code != 0:
            print("BASELINE IS ALREADY FAILING — fix before mutating\n" + out)
            return 1
        print(f"baseline: PASS  ({out.strip().splitlines()[-1]})\n")

        for label, mutate, expected_test in MUTATIONS:
            work = Path(tmp) / label.split(":")[0]
            shutil.copytree(base, work)
            mutate(work)
            code, out = run_suite(work, _suite_for(work, expected_test))

            caught = code != 0 and expected_test in out
            status = "CAUGHT " if caught else "MISSED "
            print(f"{status} {label}")
            print(f"         expected {expected_test} to fail")
            if not caught:
                failures.append(label)
                print("--- output ---\n" + out)
            shutil.rmtree(work)

    print()
    if failures:
        print(f"{len(failures)} mutation(s) NOT caught: {failures}")
        return 1
    print(f"all {len(MUTATIONS)} mutations caught by the intended test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
