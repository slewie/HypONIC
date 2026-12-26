import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.gpu.profile import ensemble, operators, predictions, run
from benchmarks.gpu.profile_report import checked, render
from benchmarks.gpu.protocol import GENERATIONS

DATA = Path(__file__).parents[1] / "benchmarks" / "gpu" / "data"
pytestmark = pytest.mark.integration


def test_weights_and_cpu_replay():
    pred, y = predictions()
    x = np.array([[-1.0] * 64, [1.0] + [-1.0] * 63, [0.0] * 64])
    actual = ensemble(x, pred, y, np)
    uniform = np.mean((pred.mean(0) - y) ** 2)
    np.testing.assert_allclose(actual, [uniform, np.mean((pred[0] - y) ** 2), uniform])
    trace = []
    result = run(
        np, (7, 64), 12, operators("numpy", "ensemble"), (pred, y), trace=trace
    )
    assert result.score == trace[-1][1]
    assert result.evaluations == 7 * (GENERATIONS + 1)


def test_offline_population_accounting():
    assert render(DATA) == (DATA / "population.md").read_text(encoding="utf-8")
    rows = json.loads((DATA / "population.json").read_text())
    with pytest.raises(ValueError):
        checked(rows[1:])
    row = next(r for r in rows if not r["first"])
    row["hit_ms"] = -1
    with pytest.raises(ValueError, match="target"):
        checked(rows)


def test_activity_report_uses_separate_device_events():
    from benchmarks.gpu.activity import render as activity

    folder = DATA.parent / "diagnostics"
    assert activity(folder) == (folder / "activity.md").read_text(encoding="utf-8")
