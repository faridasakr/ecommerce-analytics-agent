"""The only sanctioned path from a benchmark task to agent-visible text.

``benchmark/tasks.jsonl`` carries expected answers, planted truth and grading
rubrics. Systems A, B and C must receive the question and nothing else, so
every runner obtains its prompt through ``task_prompt`` rather than formatting
a task record itself. Guarded by tests/test_ground_truth_isolation.py.
"""

from __future__ import annotations

import json

from schema import TASKS_PATH

#: Fields that must never reach a system under test.
ANSWER_FIELDS = frozenset(
    {"expected", "planted_truth", "procedure", "rubric", "traps",
     "discriminates", "tolerance_pct", "answer_type"}
)


def load_tasks(path=TASKS_PATH) -> list[dict]:
    """Read every task. Grading-harness side only — never handed to a system."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def task_prompt(task: dict) -> str:
    """Return the agent-visible text for *task*: the question, and nothing else.

    Deliberately does not accept a formatting template. Any additional context
    a system needs (schema text, tool declarations) belongs in that system's
    own prompt, because those legitimately differ between systems — tool access
    is the independent variable. What this function guarantees is narrower and
    absolute: the task text every system sees is the question and nothing of
    the answer.
    """
    return task["question"]
