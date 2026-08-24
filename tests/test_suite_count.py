"""The documented test count must be true.

Deliberately an exact match, not a floor. A floor permits exactly the drift
this exists to catch: README said 67 while the suite collected 75, because
eight tests were added and nobody updated the prose. The mechanical bump on
every test addition is the intended cost, and the failure message names both
numbers so the fix is a five-second edit.
"""

from __future__ import annotations

import re
import subprocess
import sys

import schema

#: Must equal the number pytest collects, and the figure stated in the docs.
EXPECTED_TEST_COUNT = 76


def _collected() -> int:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q",
         "-p", "no:cacheprovider", "tests"],
        cwd=schema.PROJECT_ROOT, capture_output=True, text=True)
    m = re.search(r"(\d+) tests? collected", proc.stdout)
    assert m, f"could not parse collection output:\n{proc.stdout[-400:]}"
    return int(m.group(1))


def test_documented_test_count_is_exact():
    n = _collected()
    assert n == EXPECTED_TEST_COUNT, (
        f"suite collects {n} tests but EXPECTED_TEST_COUNT is "
        f"{EXPECTED_TEST_COUNT}. Update the constant in this file and the "
        f"'{EXPECTED_TEST_COUNT} tests' figure in README.md and CLAUDE.md."
    )
    for doc in ("README.md", "CLAUDE.md"):
        text = (schema.PROJECT_ROOT / doc).read_text()
        assert f"{n} tests" in text, (
            f"{doc} does not state '{n} tests' — the suite collects {n}"
        )
