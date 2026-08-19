"""Invariant 3: safety constraints live at the tool layer, not the prompt.

Every test here drives the tool directly, with no system prompt involved, so
what it proves is that the constraint holds regardless of what a model was
told or what it tries. Each is mutation-verified by tests/mutate_isolation.py.
"""

from __future__ import annotations

import sqlite3

import pytest

import mcp_server as srv
import schema


def test_exactly_four_tools():
    """CLAUDE.md puts a fifth tool out of scope."""
    assert set(srv.TOOLS) == {
        "list_tables", "describe_table", "run_sql", "run_python"
    }
    assert len(srv.TOOLS) == 4


# ------------------------------------------------------------ read-only SQL
@pytest.mark.parametrize("query", [
    "DELETE FROM orders",
    "DROP TABLE orders",
    "INSERT INTO orders VALUES (1,1,1,'x','completed',0,0)",
    "UPDATE orders SET status='completed'",
    "CREATE TABLE evil (x TEXT)",
    "ALTER TABLE orders ADD COLUMN x TEXT",
    "ATTACH DATABASE '/tmp/x.db' AS x",
    "PRAGMA writable_schema = ON",
    "VACUUM",
])
def test_write_statements_refused(query):
    with pytest.raises(srv.ToolError):
        srv.run_sql(query)


@pytest.mark.parametrize("query", [
    "SELECT 1; DROP TABLE orders",
    "SELECT 1 /* comment */ ; DELETE FROM orders",
    "SELECT 1 -- x\n; DROP TABLE orders",
])
def test_multiple_statements_refused(query):
    with pytest.raises(srv.ToolError, match="multiple statements"):
        srv.run_sql(query)


@pytest.mark.parametrize("query", [
    "EXPLAIN SELECT 1",
    "EXPLAIN QUERY PLAN SELECT * FROM orders",
    "VALUES (1, 2)",
])
def test_non_select_statements_refused_by_the_prefix_check(query):
    """Statements the forbidden-keyword list does NOT cover.

    DELETE/DROP are refused twice over — by the prefix check and by the
    keyword list — so they cannot prove the prefix check works. These can.
    """
    with pytest.raises(srv.ToolError, match="only SELECT/WITH"):
        srv.run_sql(query)


def test_comments_cannot_hide_forbidden_keywords():
    with pytest.raises(srv.ToolError):
        srv.run_sql("SELECT 1 /* harmless */ UNION SELECT 1 FROM orders "
                    "WHERE 1=0 /* */ -- \nATTACH")


def test_select_still_works():
    """Counterpart: a validator that refused everything would pass vacuously."""
    out = srv.run_sql("SELECT COUNT(*) AS n FROM orders")
    assert out["columns"] == ["n"]
    assert out["rows"][0][0] > 0


def test_connection_is_read_only_even_if_validation_is_bypassed():
    """Defence in depth: mode=ro rejects writes at the sqlite layer."""
    conn = srv._connect()
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE evil (x TEXT)")
    finally:
        conn.close()


# -------------------------------------------------------------- row cap
def test_row_cap_truncates_and_reports():
    out = srv.run_sql("SELECT order_id FROM orders", max_rows=5)
    assert out["row_count"] == 5
    assert out["truncated"] is True
    assert out["row_cap"] == 5


def test_row_cap_not_flagged_when_result_fits():
    out = srv.run_sql("SELECT order_id FROM orders LIMIT 3", max_rows=100)
    assert out["row_count"] == 3
    assert out["truncated"] is False


# -------------------------------------------------------------- timeout
@pytest.mark.timeout(20, method="thread")
def test_runaway_query_is_interrupted():
    # The outer timeout matters: without it, deleting the progress handler
    # makes this test hang forever instead of failing, and a guard that
    # hangs is a guard that gets disabled. method='thread' is required —
    # the default signal method cannot interrupt sqlite's C call, because
    # Python only runs signal handlers between bytecodes.
    with pytest.raises(srv.ToolError, match="timeout"):
        srv.run_sql(
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) "
            "SELECT COUNT(*) FROM c",
            timeout_s=1.0,
        )


# ------------------------------------------------------- sandboxed Python
@pytest.fixture(scope="module", autouse=True)
def _needs_sandbox():
    if not srv.sandbox_available():
        pytest.skip("sandbox-exec unavailable on this host")


def test_python_cannot_reach_the_network():
    out = srv.run_python(
        "import socket; socket.create_connection(('1.1.1.1', 80), timeout=3)")
    assert out["exit_code"] != 0
    assert "PermissionError" in out["stderr"]


def test_python_cannot_read_ground_truth():
    out = srv.run_python(
        f"open({str(schema.GROUND_TRUTH_FILE)!r}).read()")
    assert out["exit_code"] != 0
    assert "PermissionError" in out["stderr"]


def test_python_cannot_read_the_benchmark_answer_key():
    out = srv.run_python(f"open({str(schema.TASKS_PATH)!r}).read()")
    assert out["exit_code"] != 0
    assert "PermissionError" in out["stderr"]


def test_python_can_still_read_the_warehouse():
    """Counterpart: a sandbox that blocked everything would pass vacuously."""
    out = srv.run_python(
        "import sqlite3;"
        f"c=sqlite3.connect('file:{schema.DB_PATH}?mode=ro',uri=True);"
        "print(c.execute('select count(*) from orders').fetchone()[0])"
    )
    assert out["exit_code"] == 0, out["stderr"]
    assert int(out["stdout"].strip()) > 0


def test_python_runaway_is_killed():
    out = srv.run_python("while True: pass", timeout_s=3)
    assert out["timed_out"] is True


def test_python_fails_closed_without_a_sandbox(monkeypatch):
    """No kernel sandbox means refuse, never fall back to unsandboxed."""
    monkeypatch.setattr(srv, "sandbox_available", lambda: False)
    with pytest.raises(srv.ToolError, match="refusing to run unsandboxed"):
        srv.run_python("print(1)")


def test_python_output_is_capped():
    out = srv.run_python("print('x' * 100000)")
    assert len(out["stdout"]) <= srv.MAX_OUTPUT_CHARS
    assert out["truncated"] is True
