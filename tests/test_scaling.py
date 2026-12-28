import gzip
import json

import numpy as np
import pytest

from benchmarks.compare import single_worker
from benchmarks.scaling.design import CELLS, METHODS, PAIRS, PILOT, landscape
from benchmarks.scaling.report import DATA, compare, comparisons, validate
from benchmarks.scaling.run import trace

pytestmark = pytest.mark.integration


def test_minima_and_rotation():
    for cell in CELLS:
        target, loss = landscape(*cell, 0)
        near, previous = landscape(*cell, 0, source="Near")
        far, _ = landscape(*cell, 0, source="Far")
        assert loss(target) == previous(near) == 0
        assert np.all(np.abs(near - target) <= 0.1)
        np.testing.assert_array_equal(far, -target)
        assert loss(far) > 0
    target, aligned = landscape("smooth", "aligned", 5, 0)
    _, rotated = landscape("smooth", "rotated", 5, 0)
    x, y = np.eye(5)[:2] * 0.1

    def interaction(f):
        return f(target + x + y) - f(target + x) - f(target + y)

    assert abs(interaction(aligned)) < 1e-14
    assert abs(interaction(rotated)) > 1e-8


@pytest.mark.parametrize("method", METHODS)
def test_horizon_and_start(method):
    _, loss = landscape("rippled", "rotated", 5, 100)
    with single_worker():
        long, values = trace(method, 5, 100, loss, 60)
        short, _ = trace(method, 5, 100, loss, 30)
        start, _ = trace("Random", 5, 100, loss, 10)
        np.testing.assert_array_equal(short[:10], start)
        # GWO's first update has epoch zero for every horizon.
        assert np.array_equal(short, long[:30]) == (method != "GWO")
        np.testing.assert_allclose(values, [loss(x) for x in long])


def test_transfer_and_switch_accounting():
    target, loss = landscape("smooth", "aligned", 10, 101)
    cold, _ = trace("ACO", 10, 101, loss, 60)
    warm, values = trace("ACO", 10, 101, loss, 60, archive=target)
    assert values[0] == 0
    np.testing.assert_array_equal(warm[1:10], cold[1:10])
    hybrid, values = trace("Hybrid", 10, 101, loss, 120)
    np.testing.assert_array_equal(hybrid[:60], cold)
    center = cold[values[:60].argmin()]
    assert np.all(np.count_nonzero(hybrid[60:70] - center, axis=1) <= 1)


def test_pilot_rejects_mismatched_budget_start_and_winner():
    with gzip.open(DATA / "pilot.json.gz") as f:
        runs = json.load(f)["blocks"][0]["runs"]
    validate(PILOT[0], runs)
    for key, value in (("n", 119), ("start", runs["Near"]["start"]), ("error", 0.1)):
        altered = dict(runs)
        altered["ACO-120"] = {**runs["ACO-120"], key: value}
        with pytest.raises(ValueError, match="Invalid record"):
            validate(PILOT[0], altered)


def test_strict_effect_ties_and_multiplicity():
    values = np.array([0.89, 0.9, 1, 1.1] * 5)
    result = compare(values, np.ones(20))
    assert [result[k] for k in ("useful", "wins", "ties", "losses")] == [5, 10, 5, 5]
    with gzip.open(DATA / "pilot.json.gz") as f:
        names = json.load(f)["blocks"][0]["runs"].keys()
    errors = {k: 0.5 if k == "ACO-120" else 1.0 for k in names}
    rows = comparisons({(*c, p): errors for c in CELLS for p in PAIRS})
    primary = [r for r in rows if r["holm"] is not None]
    assert len(primary) == 64
    for row in primary:
        assert row["budget"] == 120
        assert row["holm"] == (64 / 2**20 if row["method"] == "ACO" else 1)
