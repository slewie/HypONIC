import json
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from benchmarks.noisy.calibrate import estimate
from benchmarks.noisy.workload import BASE, CAP, GRID, Workload, retrieve

pytestmark = pytest.mark.integration
ROOT = Path(__file__).parents[1] / "benchmarks" / "noisy"


def test_calibration_precedes_evaluation():
    pilot = json.loads((ROOT / "pilot.json").read_text())
    plan = json.loads((ROOT / "protocol.json").read_text())
    stats = estimate(pilot["blocks"])
    assert stats["relative_q75"] == plan["close"]
    assert stats["paired_sd"] == pilot["paired_sd"]
    assert (2.8 * stats["paired_sd"] / plan["practical"]) ** 2 <= plan["evaluation"][
        "blocks"
    ]


def test_exact_tiles_ties_and_memory():
    with threadpool_limits(limits=1):
        job = Workload(100)
        for h, w in GRID:
            result, peak = retrieve(job.queries, job.docs, (h, w))
            np.testing.assert_array_equal(result, job.reference)
            assert peak == h * w * 4
    assert BASE == 14 and min(h * w * 4 for h, w in GRID) < CAP < max(
        h * w * 4 for h, w in GRID
    )
    ids, _ = retrieve(np.ones((3, 1)), np.array([[1], [3], [3]]), (2, 2))
    assert ids.tolist() == [1, 1, 1]


def outcome(config, latency=100):
    h, w = GRID[config]
    return dict(status="ok", latency=latency, peak=h * w * 4, work=latency + 1)


def test_reservations_survive_restart_and_billing_is_idempotent():
    from benchmarks.noisy.ledger import Ledger

    key = dict(session="pilot", block=4, phase="search", limit=3)
    log = Ledger(**key)
    log.settle(log.reserve(2, "first"), outcome(2))
    for role in ("cached", "forbidden", "first"):
        with pytest.raises(ValueError):
            log.reserve(2, role)
    failed = log.reserve(3, "first")
    log = Ledger.restore(json.loads(json.dumps(log.snapshot())), **key)
    assert log.remaining == 1
    error = dict(status="error", work=12, latency=None, peak=None)
    log.settle(failed, error)
    log.settle(failed, error)
    with pytest.raises(ValueError, match="Conflicting"):
        log.settle(failed, outcome(3))
    log.settle(log.reserve(2, "repeat"), outcome(2, 70))
    assert log.remaining == 0
    batches = [dict(attempts=[0, 1], coordinator=4), dict(attempts=[2], coordinator=2)]
    bill = log.bill(batches, 3)
    assert [r["config"] for r in bill["rows"]] == [2, 3, 2]
    assert (bill["cost"], bill["repeat"]) == (190, 71)
    assert log.bill(batches, 3, 189)["cost"] == 117
    assert not log.bill(batches, 3, 116)["rows"]
    with pytest.raises(ValueError, match="Cache"):
        log.bill(batches * 2, 6)
    with pytest.raises(ValueError, match="exceeds"):
        log.bill(batches, 2)
    with pytest.raises(ValueError, match="session"):
        Ledger.restore(log.snapshot(), **dict(key, session="other"))


def test_controls_and_invalid_times_cannot_enter_bill():
    from benchmarks.noisy.ledger import Ledger

    log = Ledger("test", 0, "validation", 1)
    attempt = log.reserve(1, "check")
    with pytest.raises(ValueError, match="duration"):
        log.settle(attempt, dict(outcome(1), work=-1))
    log.settle(attempt, outcome(1))
    with pytest.raises(ValueError, match="Control"):
        log.bill([dict(attempts=[0], coordinator=0)], 2)


def observed(config, latency, role="first"):
    return dict(
        outcome(config, latency), config=config, role=role, completed=latency + 1
    )


def test_close_gap_tie_outlier_and_exhaustion():
    from benchmarks.noisy.rules import decide, shortlist

    prefix = [observed(3, 100), observed(2, 110), observed(1, 150)]
    assert decide(prefix, "ordinary") == ("explore", [])
    assert decide(prefix, "adaptive", 0.1) == ("close", [3, 2])
    assert decide(prefix, "adaptive", None) == ("uncalibrated", [])
    assert decide(prefix, "adaptive", 0.09) == ("separated", [])
    assert decide(prefix, "fixed") == ("fixed", [3, 2])
    assert decide(prefix[:1], "fixed") == ("insufficient", [])
    assert shortlist(prefix[:1]) == [3]
    assert shortlist([observed(35, 1)]) == []
    assert shortlist(prefix + [observed(3, 120, "repeat")]) == [2, 3]
    for event in (dict(peak=CAP + 1), dict(status="timeout"), dict(latency=1000)):
        repeat = dict(observed(3, 50, "repeat"), **event)
        assert shortlist(prefix + [repeat]) == [2, 1]


def test_hidden_outcomes_only_change_scoring_and_losses_are_kept():
    from benchmarks.noisy.rules import decide, score

    rows = [observed(2, 1), observed(3, 2)]
    before = decide(rows, "adaptive")
    bill = dict(rows=rows, cost=101)
    good = score(bill, {BASE: 10, 2: 9}, requests=100)
    bad = score(bill, {BASE: 10, 2: 12})
    failed = score(bill, {BASE: 10})
    assert before == decide(rows, "adaptive")
    assert good["winner"] == bad["winner"] == failed["winner"] == 2
    assert good["won"] and not bad["won"] and not failed["won"]
    assert good["payback"] == 101 and good["saving"] == -1
    assert failed["fallback"] and failed["saving"] == -101
    assert bad["payback"] is None and failed["payback"] is None
    assert score(dict(rows=[], cost=4), {BASE: 10})["saving"] == -4
    with pytest.raises(ValueError, match="baseline"):
        score(bill, {})


def test_common_prefix_and_two_slot_cap():
    from benchmarks.noisy.rules import allocation

    prefix = [observed(i, 100 + i) for i in range(18)]
    assert allocation(prefix, "ordinary", [5, 23, 24, 25]) == ("explore", [23, 24])
    assert allocation(prefix, "adaptive", [23, 24]) == ("close", [0, 1])
    assert allocation(prefix, "fixed", []) == ("fixed", [0, 1])
    assert allocation(prefix, "ordinary", [5]) == ("exhausted", [])
    assert allocation(prefix, "ordinary", [5, 18]) == ("explore", [18])
    assert [r["config"] for r in prefix] == list(range(18))


def test_paired_search_reconstructs_all_nine_rules_and_tpe_replacements():
    from benchmarks.noisy.ledger import PLAN, Ledger
    from benchmarks.noisy.search import compare, replay

    log = Ledger("synthetic", 0, "search", 2 * len(GRID))
    for role in ("first", "repeat"):
        for i in range(len(GRID)):
            log.settle(log.reserve(i, role), outcome(i, 100 + i))
    runs = compare(log)
    assert len(runs["paths"]) == 3 * len(PLAN["seeds"])
    replacements = 0
    for path in runs["paths"]:
        bills = [log.bill(replay(log, path, rule), 20) for rule in PLAN["rules"]]
        assert all(
            len(bill["rows"]) == 20 and bill["rows"][:18] == bills[0]["rows"][:18]
            for bill in bills
        )
        assert bills[0]["repeat"] == 0 and bills[1]["repeat"] > 0
        if path["method"] == "tpe":
            for batch in replay(log, path, "ordinary"):
                replacements += batch["sources"].count("duplicate")
            path["prefix"][0]["tpe"][0][1] += 1
            with pytest.raises(ValueError, match="TPE"):
                replay(log, path, "ordinary")
    assert replacements > 0
    assert len(log.bill(runs["grid"], len(GRID))["rows"]) == len(GRID)


def test_development_panels_are_paired_and_independently_priced():
    from benchmarks.noisy.analysis import evaluate, read_series, summary

    directory = ROOT / "development"
    _, pairs = read_series(directory, "development")
    rows = list(evaluate(pairs))
    assert len(rows) == 112
    row = next(
        r
        for r in rows
        if (r["block"], r["seed"], r["method"], r["rule"], r["mode"])
        == (0, 17, "local", "ordinary", "calls")
    )
    assert row["winner"] == 22
    assert row["cost"] == 35_454_100 + 4_046_600
    assert row["saving"] == (1_875_800 - 1_467_500) * 1000 - row["cost"]
    assert row["payback"] == 97
    assert summary(rows) == (directory / "table.md").read_text(encoding="utf-8")
    assert all(
        r["cost"] <= 55_000_000 and r["attempts"] % 2 == 0
        for r in rows
        if r["mode"] == "time"
    )
    # Three starts still have just one first measurement of the baseline.
    for (log, _), _ in pairs:
        assert sum(r["config"] == BASE and r["role"] == "first" for r in log.rows) == 1


def test_locked_series_rejects_replaced_block_and_changed_id(tmp_path):
    import shutil

    from benchmarks.noisy.analysis import read_series
    from benchmarks.noisy.run import digest

    root = tmp_path / "copy"
    shutil.copytree(ROOT / "development", root)
    validation = root / "validation.jsonl"
    blocks = validation.read_text().splitlines()
    validation.write_text("\n".join(reversed(blocks)) + "\n")
    with pytest.raises(ValueError, match="Changed validation"):
        read_series(root, "development")
    # Even a recomputed file checksum cannot turn this into the expected schedule.
    data = json.loads(blocks[0])
    data["ledger"]["rows"][1]["config"] = BASE
    validation.write_text(json.dumps(data) + "\n" + blocks[1] + "\n")
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(json.loads(manifest.read_text()), validation=digest(validation))
        )
    )
    with pytest.raises(ValueError, match="schedule|tile"):
        read_series(root, "development")


@pytest.mark.slow
def test_evaluation_report_rebuilds_and_primary_includes_failed_transfers(tmp_path):
    import csv
    from xml.etree import ElementTree

    from benchmarks.noisy.report import build, primary

    directory = ROOT / "evaluation"
    rows = build(directory, tmp_path)
    for name in ("blocks.svg", "results.md", "pairs.csv"):
        assert (tmp_path / name).read_text(encoding="utf-8") == (ROOT / name).read_text(
            encoding="utf-8"
        )
    ElementTree.parse(tmp_path / "blocks.svg")
    with (tmp_path / "pairs.csv").open() as file:
        paired = list(csv.DictReader(file))
    assert len(paired) == 84
    # Block 0, seed 17. The chosen ID is unchanged, so only C differs.
    assert int(paired[0]["benefit_ns"]) == (36_668_600 + 4_112_900) - (
        35_110_000 + 3_941_100
    )
    arm = next(
        r
        for r in rows
        if (r["method"], r["rule"], r["mode"]) == ("local", "adaptive", "calls")
    )
    arm.update(winner=None, saving=-arm["cost"], fallback=True)
    pairs, blocks, _ = primary(rows)
    assert len(blocks) == 28 and pairs[0]["benefit_ns"] == -arm["cost"] - 342_218_500
    rows.remove(arm)
    with pytest.raises(ValueError, match="Incomplete primary"):
        primary(rows)


def test_time_cap_stops_before_validation_and_prevents_partial_report(
    tmp_path, monkeypatch
):
    from benchmarks.noisy.analysis import read_series
    from benchmarks.noisy.run import PLAN, collect

    monkeypatch.setitem(PLAN["development"], "seconds", 0)
    output = tmp_path / "stopped"
    with pytest.raises(SystemExit, match="Time cap"):
        collect("development", output)
    assert not (output / "validation.jsonl").exists()
    with pytest.raises(ValueError, match="Incomplete search after 0/2"):
        read_series(output, "development")


@pytest.mark.parametrize(
    "failed, status, seed",
    [({14, 34}, "timeout", 17), ({14, 2}, "error", 43), (set(range(36)), "error", 17)],
)
def test_failed_random_starts_keep_their_cost_and_remaining_budget(
    failed, status, seed
):
    from tempfile import TemporaryFile

    from benchmarks.noisy.ledger import PLAN, Ledger
    from benchmarks.noisy.rules import score
    from benchmarks.noisy.search import replay, search
    from benchmarks.noisy.workload import TIMEOUT

    log = Ledger("faults", 0, "search", 2 * len(GRID))
    panels = []
    for role in ("first", "repeat"):
        panel = {}
        for i in range(len(GRID)):
            result = outcome(i, 100 + i)
            if role == "first" and i in failed:
                if status == "timeout":
                    result = dict(outcome(i, TIMEOUT), status=status)
                else:
                    result = dict(status=status, latency=None, peak=None, work=50)
            ref = log.reserve(i, role)
            log.settle(ref, result)
            panel[i] = log.rows[ref]
        panels.append(panel)
    with TemporaryFile() as f:
        path = search(f, *panels, "random", seed)
        again = search(f, *panels, "random", seed)
    for rule in PLAN["rules"]:
        batches = replay(log, path, rule)
        assert [b["attempts"] for b in batches] == [
            b["attempts"] for b in replay(log, again, rule)
        ]
        bill = log.bill(batches, 20)
        rows = bill["rows"]
        assert len(rows) == 20 and all(len(b["attempts"]) == 2 for b in batches)
        assert all(r["status"] == status for r in rows[:2])
        assert not {r["config"] for r in rows[:2]}.intersection(
            r["config"] for r in rows[2:]
        )
        assert bill["work"] == sum(r["work"] for r in rows)
        result = score(bill, {i: 1000 + i for i in range(len(GRID))})
        if len(failed) == len(GRID):
            assert (
                result["errors"] == 20
                and result["fallback"]
                and result["winner"] is None
            )
            assert result["saving"] == -bill["cost"]
        else:
            assert result["errors"] == 2 and result["confirmed"]
            assert result["repeats"] == (0 if rule == "ordinary" else 2)


def test_changed_horizon_rejected_before_report_or_csv_write(tmp_path, monkeypatch):
    import sys

    from benchmarks.noisy import analysis, report

    directory = ROOT / "evaluation"
    report_file = tmp_path / "results.md"
    report_file.write_text("unchanged")
    csv_file = tmp_path / "paths.csv"
    monkeypatch.setitem(analysis.PLAN, "requests", 1)
    with pytest.raises(ValueError, match="protocol"):
        report.build(directory, tmp_path)
    assert report_file.read_text() == "unchanged"
    assert not (tmp_path / "pairs.csv").exists()
    for flag in ([], ["--audit"]):
        monkeypatch.setattr(
            sys,
            "argv",
            ["analysis", "evaluation", str(directory), "--csv", str(csv_file), *flag],
        )
        with pytest.raises(ValueError, match="protocol"):
            analysis.main()
        assert not csv_file.exists()


def test_new_collection_locks_analysis_settings_and_rejects_drift(
    tmp_path, monkeypatch
):
    from benchmarks.noisy import analysis, run

    # Exercise the actual parent collector without timing any CPU work.
    def archived_worker(args, **kwargs):
        session, series, block, phase, lock, _ = args[-6:]
        panel = (
            (ROOT / series / (phase + ".jsonl")).read_text().splitlines()[int(block)]
        )
        data = json.loads(panel)
        data["ledger"]["session"] = session
        data["lock"] = lock
        return json.dumps(data)

    monkeypatch.setattr(run.subprocess, "check_output", archived_worker)
    output = tmp_path / "series"
    run.collect("development", output)
    lock = json.loads((output / "frozen.json").read_text())
    meta, panels = analysis.read_series(output, "development")
    assert meta["protocol"] == lock["protocol"]
    assert meta["protocol"]["plan"] == run.PLAN
    assert len(panels) == 2
    with pytest.raises(ValueError, match="Missing frozen protocol"):
        analysis.check_protocol({"source": meta["source"]})
    monkeypatch.setitem(run.PLAN, "near", 0.9)
    with pytest.raises(ValueError, match="protocol"):
        analysis.read_series(output, "development")
    with pytest.raises(ValueError, match="protocol"):
        analysis.read_series(ROOT / "development", "development")
