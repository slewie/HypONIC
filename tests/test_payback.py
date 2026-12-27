"""Verify the worked ledger and the limits of additive accounting."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from examples.payback import Bill, Check, Receipt, account

pytestmark = pytest.mark.unit


def ledger():
    path = Path(__file__).parents[1] / "examples/decision_ledger.csv"
    with path.open(encoding="utf-8", newline="") as f:
        return [
            Receipt(
                r["id"],
                r["stage"],
                "completed" if r["status"] == "ok" else r["status"],
                int(r["charge_ms"]),
                "ms",
            )
            for r in csv.DictReader(f)
        ]


def test_repeated_delivery_is_free_but_new_measurements_and_failures_are_paid():
    rows = ledger()
    original = rows.copy()
    expected = Bill(unit="ms", search=22, check=10, switch=8)
    for receipts in (rows, reversed(rows), rows * 2):
        assert account(receipts, unit="ms", switch=8) == expected
    assert rows == original
    assert expected.paid == 32
    assert (
        account([r for r in rows if r.status != "failed"], unit="ms", switch=8).paid
        == 29
    )
    # Another real measurement gets another ID, even at the same price.
    assert account(rows + [replace(rows[-1], key="9")], unit="ms", switch=8).paid == 38


def test_conflicting_confirmation_or_malformed_receipt_names_the_source():
    row = Receipt("trial-7", "search", "completed", 6, "ms")
    for changes in (
        dict(cost=7),
        dict(stage="check"),
        dict(status="failed"),
        dict(status="unknown", cost=0),
        dict(status="pending"),
        dict(status="cached"),
        dict(status="unsent"),
        dict(status="other"),
        dict(stage="other"),
        dict(unit="us"),
        dict(cost=None),
        dict(cost=6.0),
        dict(cost=True),
        dict(cost=-1),
    ):
        with pytest.raises(ValueError, match="trial-7"):
            account([row, replace(row, **changes)], unit="ms", switch=0)
    for key in ("", " 7", 7, None):
        with pytest.raises(ValueError, match="ID"):
            account([replace(row, key=key)], unit="ms", switch=0)
    with pytest.raises(ValueError, match="receipts"):
        account([], unit="ms", switch=0)


def test_overlapping_trials_use_measured_time_and_separate_stages():
    rows = [
        Receipt("a", "search", "timeout", 8, "ms"),
        Receipt("b", "search", "completed", 6, "ms"),
        Receipt("c", "search", "unsent", 0, "ms"),
        Receipt("d", "calibration", "completed", 2, "ms"),
        Receipt("e", "check", "failed", 3, "ms"),
    ]
    bill = account(rows, unit="ms", switch=4, parallel=True, search_elapsed=10)
    assert (bill.search, bill.calibration, bill.check, bill.paid) == (10, 2, 3, 15)
    for extra in (
        dict(parallel=True),
        dict(search_elapsed=10),
        dict(parallel=True, search_elapsed=7),
    ):
        with pytest.raises(ValueError, match="search_elapsed"):
            account(rows, unit="ms", switch=4, **extra)
    with pytest.raises(ValueError, match="e"):
        account(
            rows + [replace(rows[-1], status="cached", cost=0)], unit="ms", switch=4
        )


def test_only_confirmed_whole_costs_and_checked_rates():
    for value in (None, False, np.bool_(True), 1.2, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            Bill(unit="ms", search=0, switch=value)
        with pytest.raises(ValueError):
            Check(value, "ms")
    with pytest.raises(ValueError, match="eligibility"):
        Check(0, "ms", eligible=1)
    assert Check(None, "ms", eligible=False).rate is None
    assert (
        Bill(unit="us", search=np.uint64(2**64 - 1), check=np.uint64(1), switch=0).paid
        == 2**64
    )
