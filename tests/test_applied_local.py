import numpy as np
import pytest

from benchmarks.applied import adapters, audit
from benchmarks.applied.protocol import ARCHIVE, TASKS

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("origin", [0.0, -1.0, 1.0])
def test_local_plateau(task, origin, monkeypatch):
    dim = len(task.keys)
    initial = adapters.population(task, 123, 0)
    initial[0] = origin
    monkeypatch.setattr(adapters, "population", lambda *a: initial)

    def flat(p):
        return dict(params=p, score=0.0, folds=[])

    run = adapters.search(task, "Local", 123, flat, budget=120)
    assert len({tuple(r["params"].values()) for r in run["rows"]}) == 120
    diff = np.array([r["point"] for r in run["rows"][10:]]) - origin
    assert np.all(np.count_nonzero(diff, axis=1) == 1)
    if origin == 0:
        counts = np.count_nonzero(diff, axis=0)
        assert np.ptp(counts) <= 2
        assert np.array_equal(np.argmax(abs(diff), axis=1), np.arange(110) // 2 % dim)
    assert run["winner"] == 1


@pytest.mark.parametrize("task", TASKS)
def test_preserve_old_local_trajectory(task):
    run = adapters.search(
        task, "Local", 211, lambda p: dict(params=p, score=1, folds=[]), version=ARCHIVE
    )
    assert len({tuple(r["point"]) for r in run["rows"]}) < 60
    audit.replay(task, dict(**run, version=ARCHIVE))
