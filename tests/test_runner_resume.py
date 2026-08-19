"""The runner must lose no task to a mid-run quota stop.

Both behaviours here are regressions from a real incident: a per-day 429
during the first system A run wrote error rows for 7 tasks, and those rows
would have been treated as completed work on resume.
"""

from __future__ import annotations

import json

import llm
import system_a


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_errored_rows_are_not_counted_as_complete(tmp_path):
    f = tmp_path / "system_a.jsonl"
    _write(f, [
        {"task_id": "agg-01", "answer": "12345", "error": None},
        {"task_id": "join-02", "answer": "", "error": "HTTP 429: quota"},
        {"task_id": "trend-01", "answer": "", "error": "HTTP 429: quota"},
    ])
    done = system_a.completed_ids(f)
    assert done == {"agg-01"}, (
        "errored tasks must stay eligible for retry, not be skipped forever"
    )


def test_blank_answer_is_not_complete(tmp_path):
    f = tmp_path / "system_a.jsonl"
    _write(f, [{"task_id": "agg-01", "answer": "   ", "error": None}])
    assert system_a.completed_ids(f) == set()


class _QuotaProvider:
    """Succeeds once, then reports the daily quota as exhausted."""

    model = "fake"

    def __init__(self):
        self.calls = 0

    def complete(self, msgs, tools=None, *, system="", task_id=""):
        self.calls += 1
        if self.calls == 1:
            return llm.Response(text="ok", model=self.model)
        return llm.Response(model=self.model, error="daily quota",
                            daily_quota_exhausted=True)


def test_daily_quota_aborts_the_pass_instead_of_retrying(tmp_path):
    """One terminal 429 must stop the run, not produce an error row per task."""
    out = tmp_path / "out.jsonl"
    p = _QuotaProvider()
    stats = system_a.run(p, limit=5, out_path=out)

    assert stats["aborted_on_quota"] is True
    assert p.calls == 2, "runner kept calling after a terminal quota error"

    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    assert len(rows) == 1, "the quota-failed task must not be written as a row"
    assert rows[0]["error"] is None

    # The remaining tasks stay eligible on resume.
    assert system_a.completed_ids(out) == {rows[0]["task_id"]}
