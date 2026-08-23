"""Importable data contract for the warehouse.

Single source of truth for table structure and for which filesystem paths the
agent is permitted to reach. ``warehouse.py``, ``mcp_server.py`` and the tests
all import from here, so a schema change cannot silently desynchronise them.

Invariant 1 lives in this module: ``GROUND_TRUTH_DIR`` is deliberately *not*
under any entry of ``AGENT_READABLE_PATHS``, and ``is_agent_readable`` is the
only sanctioned way to decide whether a path may be opened on the agent's
behalf.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Agent-reachable.
DB_PATH = DATA_DIR / "warehouse.db"
SANDBOX_DIR = DATA_DIR / "sandbox"

#: Benchmark definitions. Contains expected answers, so it is NEVER
#: agent-reachable: only the `question` field may ever reach a system, via
#: tasks.task_prompt().
TASKS_PATH = PROJECT_ROOT / "benchmark" / "tasks.jsonl"

# NEVER agent-reachable. Read out of band by the grading harness only.
GROUND_TRUTH_DIR = DATA_DIR / "ground_truth"
GROUND_TRUTH_FILE = GROUND_TRUTH_DIR / "truth.json"

#: Every path the agent's tools may open. Anything not under one of these is
#: refused. Adding an entry here is a security-relevant change.
AGENT_READABLE_PATHS: tuple[Path, ...] = (DB_PATH, SANDBOX_DIR)

# --------------------------------------------------------------------------
# Domain vocabulary
# --------------------------------------------------------------------------

CHANNELS = ("paid_social", "organic_search", "email", "affiliate")
SEGMENTS = ("bargain", "mainstream", "premium")
DEVICES = ("mobile", "desktop", "tablet")
ORDER_STATUSES = ("completed", "cancelled")
CATEGORIES = ("apparel", "home", "electronics", "beauty", "accessories")
RETURN_REASONS = ("did_not_fit", "not_as_described", "changed_mind", "damaged")

START_DATE = "2023-01-01"
END_DATE = "2024-12-31"

#: Campaign records are absent for this month. Data-quality trap.
MISSING_CAMPAIGN_MONTH = "2024-07"

#: Invariant 5 — the six dimensions graded independently. Task definitions
#: declare which of these they discriminate on; grade.py scores them. Keeping
#: the list here stops tasks.jsonl and grade.py from drifting apart.
GRADING_DIMENSIONS = (
    "syntactic_validity",
    "data_selection",
    "numerical_correctness",
    "method_selection",
    "conclusion_correctness",
    "causal_language",
)

#: Task classes from the benchmark stratification.
TASK_CLASSES = (
    "sql_aggregation",
    "multi_table_join",
    "trend_diagnosis",
    "statistical_comparison",
    "simpsons_paradox",
    "causal_question",
    "unsupported_causality",
    "data_quality",
    "forecasting",
    "ambiguous_request",
)

# --------------------------------------------------------------------------
# Table contract
# --------------------------------------------------------------------------

TABLES: dict[str, tuple[tuple[str, str], ...]] = {
    "products": (
        ("product_id", "INTEGER PRIMARY KEY"),
        ("sku", "TEXT NOT NULL"),
        ("category", "TEXT NOT NULL"),
        ("base_price", "REAL NOT NULL"),
        ("unit_cost", "REAL NOT NULL"),
        ("launch_date", "TEXT NOT NULL"),
    ),
    "customers": (
        ("customer_id", "INTEGER PRIMARY KEY"),
        ("signup_date", "TEXT NOT NULL"),
        ("acquisition_channel", "TEXT NOT NULL"),
        ("segment", "TEXT NOT NULL"),
        ("country", "TEXT NOT NULL"),
    ),
    "sessions": (
        ("session_id", "INTEGER PRIMARY KEY"),
        ("customer_id", "INTEGER NOT NULL"),
        ("session_ts", "TEXT NOT NULL"),
        ("device", "TEXT NOT NULL"),
        ("traffic_source", "TEXT NOT NULL"),
    ),
    "orders": (
        ("order_id", "INTEGER PRIMARY KEY"),
        ("customer_id", "INTEGER NOT NULL"),
        ("session_id", "INTEGER NOT NULL"),
        ("order_ts", "TEXT NOT NULL"),
        ("status", "TEXT NOT NULL"),
        ("discount_amount", "REAL NOT NULL"),
        ("shipping_cost", "REAL NOT NULL"),
    ),
    "order_items": (
        ("order_item_id", "INTEGER PRIMARY KEY"),
        ("order_id", "INTEGER NOT NULL"),
        ("product_id", "INTEGER NOT NULL"),
        ("quantity", "INTEGER NOT NULL"),
        ("unit_price", "REAL NOT NULL"),
    ),
    "campaigns": (
        ("campaign_id", "INTEGER PRIMARY KEY"),
        ("campaign_name", "TEXT NOT NULL"),
        ("channel", "TEXT NOT NULL"),
        ("start_date", "TEXT NOT NULL"),
        ("end_date", "TEXT NOT NULL"),
        ("spend", "REAL NOT NULL"),
        ("impressions", "INTEGER NOT NULL"),
    ),
    "promo_exposures": (
        ("exposure_id", "INTEGER PRIMARY KEY"),
        ("customer_id", "INTEGER NOT NULL"),
        ("campaign_id", "INTEGER NOT NULL"),
        ("exposed_at", "TEXT NOT NULL"),
    ),
    "returns": (
        ("return_id", "INTEGER PRIMARY KEY"),
        ("order_id", "INTEGER NOT NULL"),
        ("order_item_id", "INTEGER NOT NULL"),
        ("returned_at", "TEXT NOT NULL"),
        ("refund_amount", "REAL NOT NULL"),
        ("reason", "TEXT NOT NULL"),
    ),
}

TABLE_NAMES = tuple(TABLES)


def ddl() -> list[str]:
    """CREATE TABLE statements for every table in the contract."""
    return [
        "CREATE TABLE {} (\n  {}\n)".format(
            name, ",\n  ".join(f"{col} {typ}" for col, typ in cols)
        )
        for name, cols in TABLES.items()
    ]


def schema_prompt() -> str:
    """Human-readable schema text shown to every system.

    Derived from the same TABLES contract the warehouse is built from, so a
    schema change cannot leave one system describing a stale shape. All three
    systems embed this identical text in their prompts — the schema
    description is held constant even though tool access is not.
    """
    lines = ["Tables in the e-commerce warehouse (SQLite):", ""]
    for name, cols in TABLES.items():
        body = ", ".join(f"{c} {t.split()[0]}" for c, t in cols)
        lines.append(f"  {name}({body})")
    lines += [
        "",
        "Notes:",
        "  - orders.status is one of: " + ", ".join(ORDER_STATUSES) + ".",
        "  - customers.acquisition_channel: " + ", ".join(CHANNELS) + ".",
        "  - customers.segment: " + ", ".join(SEGMENTS) + ".",
        "  - sessions.device: " + ", ".join(DEVICES) + ".",
        "  - returns rows reference the order_item they refund.",
        "  - order line revenue is order_items.quantity * order_items.unit_price.",
        f"  - data covers {START_DATE} to {END_DATE}.",
    ]
    return "\n".join(lines)


def is_agent_readable(path: Path | str) -> bool:
    """True only if *path* resolves inside AGENT_READABLE_PATHS.

    Resolution happens before comparison, so ``..`` traversal and symlinks
    cannot be used to escape the allowlist.
    """
    resolved = Path(path).resolve()
    for allowed in AGENT_READABLE_PATHS:
        allowed = allowed.resolve()
        if resolved == allowed or allowed in resolved.parents:
            return True
    return False


def validate_database(conn: sqlite3.Connection) -> None:
    """Raise if the database does not match this contract exactly.

    Checks both directions: no missing tables/columns, and no extra ones. The
    "no extra" direction is what keeps ground truth from being smuggled into
    the warehouse as an additional table.
    """
    actual = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%'"
        )
    }
    expected = set(TABLE_NAMES)
    if actual != expected:
        raise ValueError(
            f"table set mismatch; missing={sorted(expected - actual)} "
            f"unexpected={sorted(actual - expected)}"
        )
    for name, cols in TABLES.items():
        found = tuple(r[1] for r in conn.execute(f"PRAGMA table_info({name})"))
        want = tuple(c for c, _ in cols)
        if found != want:
            raise ValueError(f"{name}: columns {found} != contract {want}")
