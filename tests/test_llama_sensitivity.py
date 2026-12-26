import json

import numpy as np
import pytest

from benchmarks.llama_cpp import sensitivity as s

pytestmark = pytest.mark.unit


def test_common_start_and_reverse(monkeypatch):
    monkeypatch.setattr(s.cmp, "SEEDS", range(1))
    data = s.grid.load()
    plan = s.cmp.freeze(s.cmp.training(data))
    result = s.generate(data, plan)
    first = s.grid.table(data, "short", 0, expanded=True)[0]
    assert set(result["expanded"]) == set(s.cmp.METHODS)
    order = s.cmp.trace("short", first, "random", 0, expanded=True)
    assert len(set(order)) == s.CALLS
    assert result["expanded"]["random"] == [s.cmp.best(order, first)]
    for task in s.grid.TASKS:
        assert len(result["picks"][task][s.MATCHED]) == 1
        table = s.grid.table(data, task, 1)[0]
        order = s.cmp.trace(task, table, "ga", 0)
        assert (
            s.cmp.best(order[:20], table) == result["picks"][task]["reverse"]["ga"][0]
        )


def test_pairs_and_missing_values():
    assert (
        s.interval(np.array([2.0, np.nan]), np.array([0.0, 1.0]))
        == "1 | +2.00 [+2.00, +2.00]"
    )
    assert s.interval(np.array([np.nan]), np.array([1.0])) == "0 | —"
    assert s.summary(np.array([np.nan])) == "0 | 0 | —"


def test_replay_preserves_scores():
    data, plan = s.cmp.load()
    root = s.report.ROOT
    checks = json.loads((root / "checks.json").read_text())
    extra = json.loads((root / "sensitivity.json").read_text())
    assert s.render(data, plan, checks, extra) == (root / "sensitivity.md").read_text(
        encoding="utf-8"
    )
    extra["source"] = "other"
    with pytest.raises(ValueError, match="Unrelated"):
        s.render(data, plan, checks, extra)


def test_sensitivity_includes_exact_boundary(monkeypatch):
    monkeypatch.setattr(s.cmp, "SEEDS", range(3))
    scores = s.scores([1, 2, None], {0: 100.0, 1: 105.0, 2: 105.000001})
    assert s.summary(scores).startswith("2 | 1 |")
