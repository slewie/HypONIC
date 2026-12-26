"""Check the offline walkthrough against the full measurement archive."""

import json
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


@pytest.mark.parametrize(("cap", "winner"), [(737, 9), (800, 11), (600, None)])
def test_select_only_visited_feasible_rows(cap, winner, capsys):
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
    rows = demo.CHECK.copy()
    monkeypatch.setattr(demo, "CHECK", rows)
    rows[11] = (rows[23][0] + 1, 767)
    study = demo.search(800)
    assert study.result.best_params == demo.GRID[11]
    demo.report(study, 20000)
    assert "No finite break-even" in capsys.readouterr().out
    rows[11] = (1, 801)
    demo.report(study, 20000)
    assert "failed the independent memory check" in capsys.readouterr().out
