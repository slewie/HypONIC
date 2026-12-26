"""Check the offline walkthrough against the full measurement archive."""

import json
import subprocess
import sys
from math import ceil
from pathlib import Path

import pytest

from benchmarks.discrete.transfer import settings
from examples import memory_budget as demo

pytestmark = pytest.mark.integration
ROOT = Path(__file__).parents[1]


def test_replay_data_matches_recorded_passes():
    data = json.loads((ROOT / "benchmarks/discrete/smol.json").read_bytes())
    grid = settings("smol", data["machine"]["threads"])
    assert len(demo.GRID) == len(grid) == len(demo.SEARCH) == len(demo.CHECK) == 24
    for i, setting in enumerate(grid):
        assert demo.GRID[i] == dict(
            threads=setting.threads,
            layers=setting.layers,
            flash=setting.flash,
            batch_ubatch=(setting.batch, setting.ubatch),
        )
    for key, table in (("pass0", demo.SEARCH), ("pass1", demo.CHECK)):
        for row in data[key]:
            if row["id"] < 0:
                continue
            assert row["status"] == "ok"
            expected = (round(row["ms"][0] * 1000), ceil(row["vram"]))
            if key == "pass0":
                expected += (round(row["cost_s"] * 1000),)
            assert table[row["id"]] == expected


@pytest.mark.parametrize(
    ("cap", "winner", "above", "peak"),
    [(737, 9, 5, 809), (800, 11, 4, 813), (600, None, 20, 809)],
)
def test_select_only_visited_feasible_rows(cap, winner, above, peak, capsys):
    study = demo.search(cap)
    ids = [demo.GRID.index(t.params) for t in study.trials]
    assert ids[0] == demo.BASE == 23
    assert len(ids) == len(set(ids)) == study.result.n_evals == 20
    feasible = [i for i in ids if demo.SEARCH[i][1] <= cap]
    assert min(feasible, key=lambda i: demo.SEARCH[i][0], default=None) == winner
    assert study.result.best_params == (None if winner is None else demo.GRID[winner])
    cost = sum(demo.SEARCH[i][2] for i in ids)
    assert sum(t.cost for t in study.trials) == cost
    demo.report(study, 20000)
    out = capsys.readouterr().out
    assert f"{cost / 1000:.3f} s" in out
    assert f"above cap {above}/20 | highest observed peak {peak} MiB" in out
    if winner is None:
        assert "No feasible setting" in out and "Selected" not in out
    elif cap == 737:
        assert "Baseline exceeds" in out and "Break-even" not in out
    else:
        saving = demo.CHECK[23][0] - demo.CHECK[11][0]
        assert f"Break-even: {ceil(1000 * cost / saving)} requests" in out
        assert f"{(20000 * saving / 1e6 - cost / 1000):+.3f} s" in out
        demo.report(study, 100)
        assert f"{(100 * saving / 1e6 - cost / 1000):+.3f} s" in capsys.readouterr().out


def test_independent_check_never_changes_selection(monkeypatch, capsys):
    expected = [t.params for t in demo.search(800).trials]
    rows = demo.CHECK.copy()
    monkeypatch.setattr(demo, "CHECK", rows)
    rows[11] = (rows[23][0] + 1, 767)
    study = demo.search(800)
    assert [t.params for t in study.trials] == expected
    assert study.result.best_params == demo.GRID[11]
    demo.report(study, 20000)
    assert "No finite break-even" in capsys.readouterr().out
    rows[11] = (1, 801)
    demo.report(study, 20000)
    assert "failed the independent memory check" in capsys.readouterr().out


def test_invalid_journal_stops_before_search(tmp_path, monkeypatch, capsys):
    for path in (":memory:", "", tmp_path, tmp_path / "missing" / "log.sqlite"):
        monkeypatch.setattr(
            sys, "argv", ["demo", "--journal", str(path), "--pause-after", "7"]
        )
        with pytest.raises(SystemExit) as exc:
            demo.main()
        output = capsys.readouterr()
        assert exc.value.code == 2 and not output.out
        assert "journal" in output.err and "Traceback" not in output.err


@pytest.mark.slow
def test_two_process_recovery_and_cache(tmp_path):
    file = tmp_path / "budget.sqlite"

    def run(*extra, locked=False):
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "examples.memory_budget",
                "--journal",
                str(file),
                *extra,
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        if locked:
            assert process.returncode == 2 and not process.stdout
            assert "locked" in process.stderr and "Traceback" not in process.stderr
        else:
            process.check_returncode()
        return process.stdout

    first = run("--pause-after", "7")
    assert (
        "new evaluations 7" in first and "slots left 13" in first and "Paused" in first
    )
    with demo.journal(file, "default"):
        run(locked=True)
    resumed = run()
    assert "restored 7 | new evaluations 13" in resumed
    reference = demo.search(737)
    with demo.journal(file, "default") as log:
        complete = demo.make_study(737, log)
        assert complete.done and not complete.unresolved

        def signature(study):
            return [
                (t.id, t.params, t.value, t.constraints, t.cost, t.status)
                for t in study.trials
            ]

        assert signature(complete) == signature(reference)
        assert complete.result.best_params == reference.result.best_params
        assert log.budget.confirmed == sum(t.cost for t in reference.trials)
        assert log.budget.reserved == 0
    cached = run("--run-id", "another")
    assert "new evaluations 0 | new cache hits 20" in cached
    assert "Confirmed 0 ms" in cached and "Selected ID 9 " in cached


def test_reject_incompatible_table_or_limit(tmp_path, monkeypatch):
    file = tmp_path / "budget.sqlite"
    with demo.journal(file, "test") as log:
        demo.search(737, log, 2)
    with (
        demo.journal(file, "test") as log,
        pytest.raises(ValueError, match="Incompatible"),
    ):
        demo.search(800, log)
    monkeypatch.setattr(demo, "SEARCH", demo.SEARCH[::-1])
    with (
        demo.journal(file, "test") as log,
        pytest.raises(ValueError, match="Incompatible"),
    ):
        demo.search(737, log)


def test_unknown_keeps_reservation_until_confirmed_by_id(tmp_path):
    file = tmp_path / "budget.sqlite"
    with demo.journal(file, "test") as log:
        (trial,) = demo.make_study(737, log).ask()
        receipt = demo.evaluate(trial.params)
    with (
        demo.journal(file, "test") as log,
        pytest.raises(RuntimeError, match="Unresolved IDs"),
    ):
        demo.search(737, log)
    with demo.journal(file, "test") as log:
        restored = demo.make_study(737, log)
        records = {}

        def lookup(t):
            return records.get((log.run_id, t.id))

        assert restored.reconcile(lookup)
        assert log.budget.reserved > 0 and log.budget.confirmed == 0
        records[log.run_id, trial.id] = receipt
        assert not restored.reconcile(lookup)
        assert not restored.tell(trial.id, receipt)
        assert log.budget.confirmed == receipt.cost and log.budget.reserved == 0


def test_documented_caps_and_costs(capsys):
    demo.report(demo.search(737), 20000)
    out = capsys.readouterr().out
    assert "ID 9: 196.757 ms, 691 MiB" in out
    demo.report(demo.search(800), 20000)
    out = capsys.readouterr().out
    for value in (
        "62.797 s",
        "134.625 ms, 767 MiB",
        "129.981 ms, 767 MiB",
        "+30.083 s",
        "13523 requests",
    ):
        assert value in out


def test_break_even_boundary_from_unrounded_readings(capsys):
    study = demo.search(800)
    data = json.loads((ROOT / "benchmarks/discrete/smol.json").read_bytes())
    first = {r["id"]: r["cost_s"] for r in data["pass0"]}
    check = {r["id"]: r["ms"][0] for r in data["pass1"]}
    cost = sum(first[demo.GRID.index(t.params)] for t in study.trials)
    gain = (check[23] - check[11]) / 1000
    assert 13522 * gain < cost <= 13523 * gain
    for requests, net in ((13522, "-0.001 s"), (13523, "+0.004 s")):
        demo.report(study, requests)
        output = capsys.readouterr().out
        assert f"Net time saved over {requests} requests: {net}" in output
        assert "Break-even: 13523 requests (estimate from one check pair)" in output


def test_partial_and_full_cache_charge_only_the_current_run(tmp_path, capsys):
    path = tmp_path / "shared.sqlite"

    def run(name, pause=None):
        with demo.journal(path, name) as log:
            study = demo.search(800, log, pause)
            if study.done:
                demo.report(study, 100)
            assert log.budget.reserved == 0
            return log.budget.confirmed, capsys.readouterr().out

    first, _ = run("first", 7)
    second, partial = run("second")
    assert (first, second) == (19927, 42870)
    assert "new evaluations 13 | new cache hits 7" in partial
    assert "run cost 42.870 s" in partial and "without cache 62.797 s" in partial
    assert "-42.406 s" in partial and "Break-even: 9232 requests" in partial

    total, resumed = run("first")
    assert total == first
    assert "restored 7 | new evaluations 0 | new cache hits 13" in resumed
    assert "run cost 19.927 s" in resumed and "without cache 62.797 s" in resumed
    assert "-19.463 s" in resumed and "Break-even: 4291 requests" in resumed

    for restored in (0, 20):
        charge, cached = run("all-cached")
        assert charge == 0
        assert (
            f"restored {restored} | new evaluations 0 | new cache hits {20 - restored}"
            in cached
        )
        assert "run cost 0.000 s" in cached and "without cache 62.797 s" in cached
        assert "+0.464 s" in cached and "Break-even: 0 requests" in cached
