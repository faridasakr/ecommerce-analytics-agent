"""The app's data contract holds against the current artefacts."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import data_contract as dc  # noqa: E402


def test_all_artefacts_present_and_complete():
    if not dc.COMPARISON_CSV.exists():
        pytest.skip("results not built")
    dc.validate()


def test_fingerprint_changes_when_an_artefact_changes(tmp_path, monkeypatch):
    """A cache key that ignores the files would serve stale data forever."""
    if not dc.COMPARISON_CSV.exists():
        pytest.skip("results not built")
    before = dc.fingerprint()
    fake = tmp_path / "comparison.csv"
    fake.write_text("x" * 999)
    monkeypatch.setattr(dc, "artefacts", lambda: [fake])
    assert dc.fingerprint() != before
