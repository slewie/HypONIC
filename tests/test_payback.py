"""Verify the worked ledger and the limits of additive accounting."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from examples.payback import Bill, Check, Receipt, account, project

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


def test_strict_crossings_match_enumeration_and_actual_action():
    for base in range(5):
        for other in range(5):
            for paid in range(6):
                for fee in range(4):
                    bill = Bill(unit="ms", search=paid, switch=fee)
                    # Even a one-unit advantage recovers the largest fee and bill by 9.
                    rows = [
                        (n * base, paid + n * base, paid + fee + n * other)
                        for n in range(1, 11)
                    ]
                    whole = next(
                        (i for i, (s, k, d) in enumerate(rows, 1) if d < s), None
                    )
                    switch = next(
                        (i for i, (s, k, d) in enumerate(rows, 1) if d < k), None
                    )
                    for n, (skip, keep, deploy) in enumerate(rows, 1):
                        r = project(bill, Check(base, "ms"), Check(other, "ms"), n)
                        assert (r.skip, r.keep, r.deploy) == (skip, keep, deploy)
                        assert (r.whole_from, r.switch_from) == (whole, switch)
                        assert r.chosen == min(keep, deploy)
                        assert r.action == ("switch" if deploy < keep else "keep")


def test_boundaries_remain_exact_beyond_float_and_uint64_precision():
    top = 2**64 - 1
    bill = Bill(unit="ns", search=np.uint64(top), check=1, switch=1)
    base, other = Check(np.uint64(top), "ns"), Check(top - 1, "ns")
    tie = project(bill, base, other, top + 2)
    assert tie.skip == tie.deploy
    win = project(bill, base, other, top + 3)
    assert win.whole_from == top + 3 and win.switch_from == 2
    assert win.skip - win.deploy == 1
    assert win.bill == bill and win.volume == top + 3


def test_a_positive_saving_does_not_override_an_acceptance_rule():
    bill = account(ledger(), unit="ms", switch=8)
    base, other = Check(3, "ms"), Check(1, "ms")
    r = project(bill, base, other, 21, allow_switch=False)
    assert (r.skip, r.keep, r.deploy, r.chosen) == (63, 95, 61, 95)
    assert (r.action, r.reason) == ("keep", "switch rule not met")
    assert (r.whole_from, r.switch_from) == (21, 5)
    assert project(replace(bill, check=12), base, other, 21).whole_from == 22
    # Change the batch tariff as well as volume. No shared linear threshold.
    assert project(bill, base, Check(4, "ms"), 22).whole_from is None


def test_price_only_eligible_options_and_preserve_paid_work():
    bill = Bill(unit="ms", search=11, switch=8)
    ok, excluded, failed = (
        Check(2, "ms"),
        Check(1, "ms", False),
        Check(None, "ms", False),
    )
    for base, other, reason in [
        (None, ok, "missing baseline"),
        (excluded, ok, "ineligible baseline"),
        (failed, None, "no eligible setting"),
        (failed, excluded, "no eligible setting"),
        (ok, None, "no alternative"),
        (ok, failed, "ineligible candidate"),
    ]:
        r = project(bill, base, other, 10)
        assert r.reason == reason and r.whole_from is r.switch_from is None
        assert r.bill.paid == 11
        assert r.deploy == (39 if other is ok else None)
        assert r.skip == (20 if base is ok else None)
        assert r.chosen == r.keep == (31 if base is ok else None)


def test_require_compatible_units_and_positive_whole_horizon():
    bill = Bill(unit="ms", search=1, switch=0)
    good = Check(0, "ms")
    for n in (False, 0, -1, None, 1.5, np.nan, np.inf):
        with pytest.raises(ValueError, match="volume"):
            project(bill, good, good, n)
    for args, field in [
        ((Check(1, "us"), good), "baseline"),
        ((good, Check(1, "us")), "candidate"),
    ]:
        with pytest.raises(ValueError, match=field):
            project(bill, *args, 5)
    with pytest.raises(ValueError, match="allow_switch"):
        project(bill, good, good, 4, allow_switch="yes")


def test_durations_cannot_silently_change_rates_charges_or_volume():
    bill = Bill(unit="ms", search=np.int32(1), switch=0)
    base, candidate = Check(3, "ms"), Check(np.uint64(1), "ms")
    assert project(bill, base, candidate, np.uint64(1)).action == "switch"
    for value in (
        np.timedelta64(1_000_000, "ns"),
        np.timedelta64(1, "ms"),
        np.timedelta64("NaT", "ns"),
    ):
        with pytest.raises(ValueError, match="service rate"):
            Check(value, "ms")
        with pytest.raises(ValueError, match="volume"):
            project(bill, base, candidate, value)
        with pytest.raises(ValueError, match="switch"):
            replace(bill, switch=value)
        with pytest.raises(ValueError, match="trial-5 cost"):
            account(
                [Receipt("trial-5", "search", "completed", value, "ms")],
                unit="ms",
                switch=0,
            )
