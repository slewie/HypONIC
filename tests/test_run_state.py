"""Repeated solves and objective callbacks must not share mutable results."""

import numpy as np
import pytest

from hyponic import GA, IWPSO, PSO

pytestmark = pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA])


def problem(function, direction="min"):
    return dict(lb=[0.0], ub=[1.0], minmax=direction, fit_func=function)


@pytest.mark.parametrize("budget", [1, 2, 3])
def test_history_is_a_snapshot_of_one_run(algorithm, budget):
    solver = algorithm(population_size=2, seed=0, max_evals=budget)
    solver.solve(problem(lambda x: 1))
    first = solver.history
    before = first.get_global_best()[0]
    solver.solve(problem(lambda x: 9, "max"))
    assert solver.history.get_global_best()[1] == 9
    assert len(first.get_history()["epoch_time_list"]) == (budget - 1) // 2
    for read in (first.get_global_best, first.get_current_best):
        x, score = read()
        assert score == 1
        x[:] = -1
        assert (read()[0] >= 0).all()
    np.testing.assert_array_equal(first.get_global_best()[0], before)


@pytest.mark.parametrize("budget", [2, 4])
@pytest.mark.parametrize("raises", [False, True])
def test_failed_retry_cannot_report_an_older_result(algorithm, budget, raises):
    solver = algorithm(population_size=2, seed=0, max_evals=budget)
    solver.solve(problem(lambda x: 9))
    first = solver.history

    def fail(x):
        if raises:
            raise LookupError("unavailable")
        return np.nan

    with pytest.raises(LookupError if raises else ValueError):
        solver.solve(problem(fail))
    assert solver.n_failures == solver.n_evals == (1 if raises else 2)
    assert solver.get_best_score() is solver.get_best_solution() is None
    assert solver.get_current_best_score() is solver.get_current_best_solution() is None
    assert solver.history.get_global_best() == (None, None)
    assert solver.history.get_current_best() == (None, None)
    assert all(len(values) == 0 for values in solver.get_history().values())
    assert first.get_global_best()[1] == 9
    assert solver.solve(problem(lambda x: -1))[1] == -1
    assert solver.n_failures == 0


def test_invalid_settings_clear_prior_results(algorithm):
    solver = algorithm(population_size=2, seed=0, max_evals=2)
    solver.solve(problem(lambda x: 9))
    solver.population_size = 0
    with pytest.raises(ValueError, match="population_size"):
        solver.solve(problem(np.sum))
    assert solver.get_best_score() is solver.get_best_solution() is None
    assert solver.n_evals == 0
    with pytest.raises(RuntimeError, match="history"):
        solver.get_history()
