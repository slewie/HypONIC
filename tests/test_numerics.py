"""Numerical edge cases shared by the generational optimizers."""

import numpy as np
import pytest

from hyponic import GA, IWPSO, PSO


@pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA])
@pytest.mark.parametrize("dtype,lo,hi", [(np.uint8, 0, 10), (np.int8, -100, 100)])
def test_integer_bounds(algorithm, dtype, lo, hi):
    lb, ub = np.full(2, lo, dtype=dtype), np.full(2, hi, dtype=dtype)
    solver = algorithm(epoch=2, population_size=4, seed=0)

    def objective(x):
        assert np.all((lb <= x) & (x <= ub))
        return x @ x

    x, score = solver.solve(dict(lb=lb, ub=ub, minmax="min", fit_func=objective))
    assert solver.n_evals == 12
    assert score == x @ x
    np.testing.assert_array_equal(solver.intervals, [hi - lo] * 2)


@pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA])
@pytest.mark.parametrize("lo,hi", [(np.nan, 0), (0, np.inf), (-1e308, 1e308)])
def test_nonfinite_width_rejected_before_evaluation(algorithm, lo, hi):
    solver = algorithm(seed=0)
    with np.errstate(all="raise"), pytest.raises(ValueError, match="finite"):
        solver.solve(dict(lb=[lo], ub=[hi], minmax="min", fit_func=np.sum))
    assert solver.n_evals == 0
