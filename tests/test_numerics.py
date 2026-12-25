"""Numerical edge cases shared by the generational optimizers."""

import numpy as np
import pytest

from hyponic import GA, IWPSO, PSO

pytestmark = pytest.mark.unit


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


@pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA])
@pytest.mark.parametrize("direction,sign", [("min", 1), ("max", -1)])
def test_large_integer_scores_choose_the_right_point(algorithm, direction, sign):
    def objective(x):
        return np.int64(sign * (2**53 + int(x[0] > 0.5)))

    solver = algorithm(population_size=2, seed=0, max_evals=2)
    point, score = solver.solve(
        dict(lb=[0], ub=[1], minmax=direction, fit_func=objective)
    )
    assert int(objective(point)) == int(score) == sign * 2**53


@pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA])
@pytest.mark.parametrize("direction,sign", [("min", 1), ("max", -1)])
def test_precision_change_after_initialization(algorithm, direction, sign):
    # The first improvement cannot be represented in a float64 buffer.
    initial = float(2**53 + 4)
    values = iter([initial, initial, initial, initial, 2**53 + 3, np.nan, 2**53 + 5])
    log = []

    def objective(x):
        log.append(x.copy())
        return sign * next(values)

    solver = algorithm(population_size=2, seed=0, max_evals=7)
    point, score = solver.solve(
        dict(lb=[0], ub=[1], minmax=direction, fit_func=objective)
    )
    assert int(score) == sign * (2**53 + 3)
    np.testing.assert_array_equal(point, log[4])
    history = solver.get_history()
    assert list(map(int, history["global_best_fitness_list"])) == [
        sign * int(initial),
        sign * (2**53 + 3),
        sign * (2**53 + 3),
    ]
    assert int(solver.history.get_current_best()[1]) == sign * (2**53 + 5)
    if algorithm is not GA:
        assert int(solver.p_best[0]) == int(score)


@pytest.mark.parametrize("direction,sign", [("min", 1), ("max", -1)])
def test_roulette_resolves_adjacent_large_integers(direction, sign):
    solver = GA(minmax=direction)
    large = 2**64
    solver.scores = np.array(
        [sign * large, sign * (large + 1), sign * (large + 2), np.inf],
        dtype=object,
    )
    np.testing.assert_allclose(solver._selection_probabilities(), [2 / 3, 1 / 3, 0, 0])
