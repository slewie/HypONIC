import json
from pathlib import Path
from statistics import median

import numpy as np
import pytest

from benchmarks.gpu.quality import protocol as p
from benchmarks.gpu.quality import workload as w

pytestmark = pytest.mark.integration


def test_pilot_targets_and_disjoint_seeds():
    reference = json.loads(
        Path(w.__file__).with_name("data").joinpath("pilot.json").read_text()
    )
    seen = set(w.PILOT)
    for name in w.SIZES:
        row = reference[name]
        assert row["inputs"] == p.VALIDATION[name]
        assert (
            int(median(x[11] for x in row["paths"]))
            == p.TARGET[name]
            < min(row["single"])
        )
        assert min(row["times"], key=lambda k: median(row["times"][k])) == str(
            p.THREADS[name]
        )
        for session in p.SESSIONS:
            runs = list(p.schedule(name, session))
            assert len(runs) == 21 and len(set(x[2] for x in runs) - seen) == len(runs)
            seen.update(x[2] for x in runs)
            assert (
                len({tuple(m for i, m, _ in runs if i == b) for b in range(1, 7)}) == 6
            )


def test_router_zero_vector_boundary_and_partial_batch():
    rng = np.random.default_rng(70)
    pred = rng.normal(size=(w.DIM, 35))
    correct = rng.integers(0, 2, size=(35, 2))
    x = rng.uniform(-1, 1, (37, w.DIM))
    x[0] = -1
    data = pred, correct
    expected = [w.check(r, data)["loss"] for r in x]
    np.testing.assert_array_equal(w.loss(x, *w.inputs(data), np), expected)
    np.testing.assert_array_equal(
        w.cpu_loss(x, *w.inputs(data), np.empty((w.POP, 35))), expected
    )
    assert w.check(x[0], data) == w.check(np.zeros(w.DIM), data)
    pred[:] = 0.15
    assert (
        w.loss(x, *w.inputs(data), np) == 3 * 35 + 20 * (35 - correct[:, 1].sum())
    ).all()
