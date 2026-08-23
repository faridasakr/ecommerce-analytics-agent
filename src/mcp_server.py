"""The agent's tool layer: exactly four tools, with the safety constraints.

Invariant 3 — safety lives here, not in a prompt. Every limit below is
enforced by the tool itself, so it holds regardless of what a system was told
or what it decides to try:

  read-only SQL   sqlite opened mode=ro, query_only pragma, and statement
                  validation that rejects anything but a single SELECT/WITH
  query timeout   a sqlite progress handler that aborts mid-query
  row cap         fetch stops at MAX_ROWS and reports truncation
  sandboxed Python  a kernel-level sandbox-exec profile denying network and
                  denying reads of ground truth and the benchmark answer key,
                  plus a CPU rlimit and a wall-clock timeout

The Python sandbox FAILS CLOSED: if the kernel sandbox is unavailable, the
tool refuses to run rather than falling back to an unsandboxed subprocess.
Degrading silently would leave invariant 1 resting on nothing.
"""

from __future__ import annotations

import resource
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

from schema import (
    DB_PATH, GROUND_TRUTH_DIR, SANDBOX_DIR, TABLE_NAMES, TASKS_PATH,
)

SQL_TIMEOUT_S = 5.0
MAX_ROWS = 1000
PYTHON_TIMEOUT_S = 30
PYTHON_CPU_SECONDS = 25
MAX_OUTPUT_CHARS = 20_000

SANDBOX_EXEC = "/usr/bin/sandbox-exec"

#: Only these may begin a statement. Everything else is refused before sqlite
#: ever sees it.
ALLOWED_PREFIXES = ("select", "with")

#: Refused anywhere in a statement, as defence in depth behind mode=ro.
FORBIDDEN = (
    "attach", "detach", "pragma", "insert", "update", "delete", "drop",
    "create", "alter", "replace", "vacuum", "reindex", "savepoint", "begin",
    "commit", "rollback", "load_extension",
)


class ToolError(Exception):
    """Raised when a tool refuses. Systems see this as a failed tool call."""


# --------------------------------------------------------------------- SQL

def _strip_sql(sql: str) -> str:
    """Remove comments so keyword checks cannot be evaded by hiding them."""
    out, i, n = [], 0, len(sql)
    while i < n:
        if sql.startswith("--", i):
            i = sql.find("\n", i)
            if i == -1:
                break
        elif sql.startswith("/*", i):
            j = sql.find("*/", i)
            i = n if j == -1 else j + 2
        else:
            out.append(sql[i])
            i += 1
    return "".join(out)


def _validate_sql(sql: str) -> str:
    body = _strip_sql(sql).strip().rstrip(";").strip()
    if not body:
        raise ToolError("empty query")
    if ";" in body:
        raise ToolError("multiple statements are not allowed")
    lowered = body.lower()
    if not lowered.startswith(ALLOWED_PREFIXES):
        raise ToolError(
            f"only SELECT/WITH queries are allowed, got: {body.split()[0]!r}"
        )
    import re
    for word in FORBIDDEN:
        if re.search(rf"\b{word}\b", lowered):
            raise ToolError(f"forbidden keyword in read-only context: {word!r}")
    return body


def _connect():
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")
    return conn


def run_sql(query: str, max_rows: int = MAX_ROWS,
            timeout_s: float = SQL_TIMEOUT_S) -> dict:
    """Execute one read-only SELECT and return at most *max_rows* rows."""
    body = _validate_sql(query)
    conn = _connect()
    deadline = time.monotonic() + timeout_s

    def _watchdog():
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(_watchdog, 1000)
    try:
        cur = conn.execute(body)
        rows = cur.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        rows = rows[:max_rows]
        cols = [d[0] for d in cur.description] if cur.description else []
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            raise ToolError(f"query exceeded {timeout_s}s timeout") from exc
        raise ToolError(f"sql error: {exc}") from exc
    finally:
        conn.set_progress_handler(None, 0)
        conn.close()
    return {
        "columns": cols,
        "rows": [list(r) for r in rows],
        "row_count": len(rows),
        "truncated": truncated,
        "row_cap": max_rows,
    }


def list_tables() -> dict:
    """Names of every table the agent may query."""
    conn = _connect()
    try:
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    finally:
        conn.close()
    return {"tables": names}


def describe_table(table: str) -> dict:
    """Column names and types for one table, plus its row count."""
    if table not in TABLE_NAMES:
        raise ToolError(
            f"unknown table {table!r}; call list_tables() for valid names"
        )
    conn = _connect()
    try:
        cols = [{"name": r[1], "type": r[2], "notnull": bool(r[3]),
                 "primary_key": bool(r[5])}
                for r in conn.execute(f"PRAGMA table_info({table})")]
        n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()
    return {"table": table, "columns": cols, "row_count": n}


# ------------------------------------------------------------------ Python

def sandbox_available() -> bool:
    return Path(SANDBOX_EXEC).exists()


def _profile(denied: list[Path]) -> str:
    """SBPL profile: allow ordinary work, deny network and the answer keys.

    Written as allow-default plus targeted denies rather than deny-default.
    A deny-default profile for a full CPython process needs a long allowlist
    that drifts with every interpreter change, and a profile that is wrong
    fails open in practice because the tool stops working and gets loosened.
    The two things that must never happen — reaching the network, and reading
    ground truth or the benchmark answers — are denied explicitly and are
    verified by mutation tests.
    """
    lines = ["(version 1)", "(allow default)", "(deny network*)"]
    for path in denied:
        lines.append(f'(deny file-read* (subpath "{path.resolve()}"))')
    return "\n".join(lines) + "\n"


def run_python(code: str, timeout_s: int = PYTHON_TIMEOUT_S) -> dict:
    """Run *code* in a sandboxed subprocess with no network access.

    Fails closed: without the kernel sandbox the tool refuses to run at all.
    """
    if not sandbox_available():
        raise ToolError(
            "python sandbox unavailable (no sandbox-exec); refusing to run "
            "unsandboxed — this would break invariant 1"
        )

    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="run-", dir=SANDBOX_DIR))
    script = workdir / "snippet.py"
    script.write_text(code)
    profile = workdir / "profile.sb"
    profile.write_text(_profile([GROUND_TRUTH_DIR, TASKS_PATH.parent]))

    def _limits():
        resource.setrlimit(
            resource.RLIMIT_CPU, (PYTHON_CPU_SECONDS, PYTHON_CPU_SECONDS))

    import sys
    cmd = [SANDBOX_EXEC, "-f", str(profile), sys.executable, str(script)]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s,
            cwd=workdir, preexec_fn=_limits,
            env={"PATH": "/usr/bin:/bin", "HOME": str(workdir),
                 "PYTHONDONTWRITEBYTECODE": "1"},
        )
        out, err, code_ = proc.stdout, proc.stderr, proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        err = (exc.stderr or "") + f"\n[killed after {timeout_s}s]"
        code_, timed_out = -1, True
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    return {
        "stdout": out[:MAX_OUTPUT_CHARS],
        "stderr": err[:MAX_OUTPUT_CHARS],
        "exit_code": code_,
        "timed_out": timed_out,
        "truncated": len(out) > MAX_OUTPUT_CHARS or len(err) > MAX_OUTPUT_CHARS,
    }


def tool_schemas() -> list[dict]:
    """JSON-schema declarations for the four tools.

    Only system C receives this list — it is the one system that chooses its
    own tool calls. B calls run_sql directly from its fixed workflow and is
    never shown the tool surface, and A has no tool access at all. That
    difference is deliberate and is the benchmark's independent variable.
    """
    return [
        {"name": "list_tables",
         "description": "List every table in the warehouse.",
         "parameters": {"type": "object", "properties": {}}},
        {"name": "describe_table",
         "description": "Columns, types and row count for one table.",
         "parameters": {"type": "object",
                        "properties": {"table": {"type": "string"}},
                        "required": ["table"]}},
        {"name": "run_sql",
         "description": ("Execute one read-only SELECT/WITH query against the "
                         f"warehouse. Returns at most {MAX_ROWS} rows."),
         "parameters": {"type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"]}},
        {"name": "run_python",
         "description": ("Run Python in a sandbox with no network access. "
                         "numpy and scipy are available. Print results to "
                         "stdout. Connect to the warehouse read-only at "
                         f"{DB_PATH}."),
         "parameters": {"type": "object",
                        "properties": {"code": {"type": "string"}},
                        "required": ["code"]}},
    ]


#: Exactly four tools. CLAUDE.md puts a fifth out of scope; the count is
#: asserted by tests/test_tool_safety.py.
TOOLS = {
    "list_tables": list_tables,
    "describe_table": describe_table,
    "run_sql": run_sql,
    "run_python": run_python,
}
