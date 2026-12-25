import json

import pytest

from benchmarks.llama_cpp import compare_grid as compare
from benchmarks.llama_cpp import grid, report

pytestmark = pytest.mark.unit


def test_selections_are_frozen_before_validation(monkeypatch):
    monkeypatch.setattr(compare, "SEEDS", range(1))
    training = {task: {p: float(1 + p) for p in grid.ids(task)} for task in grid.TASKS}
    plan = compare.freeze(training)
    compare.validate(plan, training)
    assert all(
        len(row["order"]) == max(compare.budgets(row["task"])) for row in plan["rows"]
    )
    assert {row["method"] for row in plan["rows"]} == set(compare.METHODS)
    empty = {p: None for p in grid.ids("short")}
    for row in compare.evaluate(plan["rows"], "short", empty):
        assert row["success"] == row["hits"] == 0 and row["gap"] is None
    monkeypatch.setattr(compare, "training", lambda _: training)
    compare.verify({}, plan)
    a, b = plan["rows"][2:4]
    for key in ("order", "picks"):
        a[key], b[key] = b[key], a[key]
    compare.validate(plan, training)
    with pytest.raises(ValueError, match="Trajectory mismatch"):
        compare.verify({}, plan)
    plan["rows"][0]["picks"][0] = -1
    with pytest.raises(ValueError, match="Invalid trace"):
        compare.validate(plan, training)


def test_reference_requires_matching_checks_and_grid():
    data, plan = compare.load()
    checks = json.loads((report.ROOT / "checks.json").read_text())
    assert compare.render(data, plan, checks) == (
        report.ROOT / "comparison.md"
    ).read_text(encoding="utf-8")
    checks["spec"]["plan"] = "unrelated"
    with pytest.raises(ValueError, match="Unrelated"):
        compare.render(data, plan, checks)
    data["rows"][1]["ms"][1] += 1
    with pytest.raises(ValueError, match="Changed training"):
        compare.validate(plan, compare.training(data))


def test_inclusive_five_percent_uses_nanoseconds():
    times = {0: 100.0, 1: 104.999999, 2: 105.0, 3: 105.000001, 4: None}
    rows = [
        dict(task="short", method="random", picks=[p], order=[p]) for p in (1, 2, 3, 4)
    ]
    result = next(compare.evaluate(rows, "short", times))
    assert (result["hits"], result["success"], result["runs"]) == (2, 3, 4)
    assert result["mid"] == compare.gap_percent(0.000021, 0.000020) == 5
    with pytest.raises(ValueError, match="nanoseconds"):
        compare.gap_percent(1.0, 0.0)
