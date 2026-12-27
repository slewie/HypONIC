# Deterministic step checks for the five individual-update solvers.

import numpy as np
import pytest

import hyponic as hp

pytestmark = pytest.mark.unit


def problem(fn, direction="min", dimensions=1):
    return dict(
        lb=[-1.0] * dimensions, ub=[1.0] * dimensions, minmax=direction, fit_func=fn
    )


@pytest.mark.parametrize("direction,sign", [("min", 1), ("max", -1)])
def test_annealing_accepts_against_current_score_and_preserves_record(direction, sign):
    from math import exp
    from unittest.mock import Mock

    solver = hp.SA(population_size=1, epoch=50, seed=5, max_evals=3)
    scores = iter([0, sign, 2 * sign])
    solver.initialize(problem(lambda x: next(scores), direction))
    original = solver.get_best_solution()
    solver.rng = Mock()
    solver.rng.uniform.return_value = np.array([[0.05]])
    solver.rng.random.side_effect = [np.nextafter(exp(-1), 0), 0.1]
    solver.evolve(0)
    assert solver.get_current_best_score() == sign
    assert solver.get_best_score() == 0
    np.testing.assert_array_equal(solver.get_best_solution(), original)
    solver.evolve(1)
    assert solver.get_current_best_score() == sign
    solver.rng.random.side_effect = None
    solver.rng.random.return_value = exp(-1)
    assert not solver._accept_move(sign, 0, 1.0)
    assert solver._accept_move(-sign, 0, 0.01)
    assert solver._accept_move(0, 0, 0.01)
    assert not solver._accept_move(sign * np.inf, sign * np.inf, 1)


def test_annealing_huge_integer_gap_does_not_overflow():
    values = iter([10**500, 10**501, 10**500 - 1])
    solver = hp.SA(epoch=2, population_size=1, seed=0)
    with np.errstate(all="raise"):
        _, score = solver.solve(problem(lambda x: next(values)))
    assert score == 10**500 - 1
    assert solver.get_history()["global_best_fitness_list"].tolist() == [10**500, score]
