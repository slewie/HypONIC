import json

import pytest

from benchmarks.llama_cpp import budget, compare_grid, grid, report

pytestmark = pytest.mark.unit


def test_reclaim_duplicate_slots_without_changing_original_history():
    row = dict(task="short", order=[7] * 20, seed=5)
    order = budget.unique(row)
    assert order[:2] == [63, 7] and len(set(order)) == 20
    assert row["order"] == [7] * 20
    assert budget.unique(row) == order
    assert set(order) <= set(grid.ids("short"))


def test_duplicate_winner_and_missing_validation():
    rows = [
        dict(point=p, repeat=k, ms=[t, t], wall_s=1, cost_s=2, ram=800, vram=750)
        for p, times in [(-1, [10, 10, 10]), (5, [1, 15, 20]), (6, [7, 8, 9])]
        for k, t in enumerate(times)
    ]
    values = compare_grid.checked_values(rows, {5, 6})
    assert grid.winner(values["short"]) == 6
    rows[-1]["vram"] = 1000
    assert grid.winner(compare_grid.checked_values(rows, {5, 6})["limited"]) == -1
    with pytest.raises(ValueError):
        compare_grid.checked_values(rows[:-1], {5, 6})


def test_budget_report():
    data, plan = compare_grid.load()
    obs = json.loads((report.ROOT / "budget.json").read_text())
    assert budget.render(data, plan, obs) == (report.ROOT / "budget.md").read_text(
        encoding="utf-8"
    )
    obs["spec"]["seed"] = -1
    with pytest.raises(ValueError, match="Changed shortlist"):
        budget.render(data, plan, obs)


def test_pooled_cost_counts_shared_observations_once():
    data, plan = compare_grid.load()
    obs = json.loads((report.ROOT / "budget.json").read_text())
    lines = budget.accounting(data, plan, obs)
    pools = [budget.pooled(plan, t) for t in grid.TASKS]
    assert list(map(len, pools)) == [32, 50, 52]
    assert any(
        line.startswith(f"| Union | 360 | {len(set.union(*pools))} | 64 |")
        and line.endswith("| 18 | 44.67 |")
        for line in lines
    )
    assert any(line.startswith("| Total | 164 |") for line in lines)
    assert len({r["point"] for r in obs["rows"]}) == 6


def test_budget_rejects_bad_costs_and_group_measurements():
    data, plan = compare_grid.load()
    obs = json.loads((report.ROOT / "budget.json").read_text())
    first, second = obs["grouped"]
    for change in (
        dict(wall_s=0),
        dict(wall_s=float("inf")),
        dict(vram=None),
        dict(points={}),
        dict(points={**first["points"], "3": [0, 1]}),
        dict(points={**first["points"], "3": [1]}),
    ):
        with pytest.raises(ValueError, match="budget.json group 0"):
            budget.validate_groups([{**first, **change}, second])
    obs["rows"][0]["cost_s"] = -2
    with pytest.raises(ValueError, match="budget.json ID"):
        budget.render(data, plan, obs)
