"""M17 archival accounting and information boundaries."""

import json
from dataclasses import replace
from statistics import mean

import pytest

from benchmarks.budget import archive, pilot, policy, verify
from benchmarks.noisy.ledger import Ledger
from benchmarks.noisy.workload import BASE, CAP

pytestmark = pytest.mark.integration


def row(i, t, status="ok", peak=1):
    return dict(config=i, latency=t, work=10, status=status, peak=peak)


def paid(*rows):
    return archive.prefix(
        dict(rows=rows, work=10 * len(rows), coordinator=3 if rows else 0)
    )


def test_keep_failed_search_and_invalid_transfer():
    control = ({BASE: 12, 3: 1}, {2: [7, 8, 7, 8, 7]})
    assert archive.outcome(paid(), control, 10, 5)["total"] == 120
    failed = paid(row(1, None, "error"), row(2, 2, peak=CAP + 1))
    assert (failed.errors, failed.violations, failed.winner) == (1, 1, None)
    assert archive.outcome(failed, control, 10, 5)["total"] == 143
    tied = paid(row(3, 5), row(2, 5))
    assert tied.winner == 2
    result = archive.outcome(tied, control, 10, 5)
    assert result["failed"] and result["total"] == 180
    assert archive.outcome(tied, control, 10, 1)["confirmation"] == 7
    with pytest.raises(ValueError, match="baseline"):
        archive.controls([(None, (Ledger("x", 0, "validation", 1), None))])


def test_lost_reply_and_double_charge():
    log = Ledger("x", 0, "search", 2)
    ref = log.reserve(1, "first")
    batch = dict(attempts=[ref], coordinator=1)
    with pytest.raises(ValueError, match="unresolved"):
        log.bill([batch], 2)
    log.settle(ref, dict(status="error", work=5, latency=None, peak=None))
    with pytest.raises(ValueError, match="Cache hit"):
        log.bill([batch, batch], 2)


def test_paired_integrity(monkeypatch):
    def broken(*args):
        yield "local", 17, "ordinary", "explore", [dict(attempts=[0])] * 10

    monkeypatch.setattr(archive.m9, "paths", broken)
    with pytest.raises(ValueError, match="Incomplete pair"):
        archive.restore([((None, None), None)])


def test_ratio_boundary_and_missing_data():
    p = paid(row(BASE, 10), row(1, 7), row(2, 9), row(3, 9))
    table = {"10": dict(V=0, threshold=None), "100": dict(V=8, threshold=0.7)}
    assert policy.decide(10, table) == (0, "pass")
    assert policy.decide(100, table, p) == (4, "stop")
    assert policy.decide(100, table, replace(p, ratio=None)) == (8, "missing")
    assert policy.decide(100, table, replace(p, ratio=0.71)) == (8, "continue")
    table["100"]["threshold"] = None
    assert policy.decide(100, table, p) == (8, "missing")


def test_unpaid_suffix_and_validation_cannot_change_stop():
    dev = archive.load("development")
    train, controls = archive.restore(dev), archive.controls(dev)
    settings = policy.fit(train, controls)
    pairs = archive.load("evaluation")
    paths = archive.restore(pairs)
    before = next(r for r in policy.choices(paths, settings) if r["reason"] == "stop")
    key = before["block"], before["method"], before["seed"]
    for k in list(paths[key]):
        if k == "time" or k > 4:
            paths[key][k] = None
    pairs[key[0]][1][0].rows.clear()
    assert policy.fit(train, controls) == settings
    assert next(policy.choices({key: paths[key]}, settings))["N"] == 10
    table = settings[key[1]]
    assert policy.decide(before["N"], table, paths[key][4]) == (4, "stop")
    with pytest.raises(ValueError, match="baseline"):
        archive.controls(pairs)


def test_volume_error_changes_service_bill_only():
    settings, actions = pilot.locked()
    pairs = archive.load("evaluation")
    paths, checks = archive.restore(pairs), archive.controls(pairs)

    def pick(factor):
        return next(
            r
            for (b, m, s, n), r in pilot.records(
                paths, checks, settings, actions, factor, 0
            )
            if m == "local" and n == 100
        )["V"]

    a, b = pick(0.5), pick(2)
    assert a["trials"] == b["trials"] == 6
    assert a["winner"] == b["winner"]
    assert b["total"] - a["total"] == 150 * a["service"]


def test_equal_block_and_volume_weights():
    values = [
        ((0, "m", 1, 10), 0),
        ((0, "m", 2, 10), 0),
        ((0, "m", 1, 100), 1),
        ((1, "m", 1, 10), 1),
    ]
    assert mean(pilot.blocks(values)) == 0.75


def test_tampered_archive(tmp_path):
    (tmp_path / "protocol.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed input"):
        archive.load("development", tmp_path)


@pytest.mark.slow
def test_reproduction_and_independent_check(tmp_path, monkeypatch):
    pilot.run(tmp_path)
    # Older Python versions round floating sums differently in leave-one-out means.
    verify.verify(tmp_path)
    verify.verify()
    original = verify.read

    def changed(name):
        rows = original(name)
        if name == "choices.csv":
            rows[0]["winner"] = "99"
        return rows

    monkeypatch.setattr(verify, "read", changed)
    with pytest.raises(ValueError, match="choices"):
        verify.select(
            verify.raw("evaluation"),
            json.loads((archive.HERE / "settings.json").read_text()),
        )


@pytest.mark.parametrize(
    "name,change",
    [
        ("costs.csv", "drop"),
        ("contrasts.csv", "drop"),
        ("contrasts.csv", "replace"),
        ("contrasts.csv", "alias"),
        ("costs.csv", "duplicate"),
    ],
)
def test_exact_design(tmp_path, name, change):
    lines = (archive.HERE / name).read_text().splitlines()
    if change == "drop":
        lines.pop()
    elif change == "duplicate":
        lines[-1] = lines[1].replace(",1,0,", ",1.0,0,", 1)
    else:
        i = next(
            i for i, line in enumerate(lines) if line.startswith("local,all,1,0,A/V,")
        )
        lines[i] = (
            "local,all,1,0,V/V," + ",".join(["0"] * 11)
            if change == "replace"
            else lines[i].replace(",1,0,", ",1.0,0,")
        )
    (tmp_path / name).write_text(chr(10).join(lines))
    with pytest.raises(ValueError, match="design"):
        verify.checked_table(tmp_path, name)


def test_primary_required_even_without_table(tmp_path):
    with pytest.raises(FileNotFoundError, match="primary.json"):
        verify.verify(tmp_path)
    primary = json.loads((archive.HERE / "primary.json").read_text())
    primary["interval"][0] = 0
    (tmp_path / "primary.json").write_text(json.dumps(primary))
    with pytest.raises(AssertionError):
        verify.verify(tmp_path)


def test_strict_payback_and_balanced_portfolio():
    from benchmarks.budget.diagnostics import first_positive

    assert first_positive(8, 2) == 5
    assert first_positive(8, 2, 4) == 8
    assert first_positive(8, 0) is None
