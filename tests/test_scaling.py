import numpy as np
import pytest

from benchmarks.compare import single_worker
from benchmarks.scaling.design import CELLS, METHODS, landscape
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
