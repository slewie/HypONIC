"""Repeated solves and objective callbacks must not share mutable results."""

import numpy as np
import pytest

from hyponic import GA, IWPSO, PSO, Random

pytestmark = [
    pytest.mark.unit,
    pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA, Random]),
]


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


def test_callback_can_retain_points_without_copying(algorithm):
    log = []

    def objective(x):
        log.append((x, x @ x))
        return log[-1][1]

    solver = algorithm(population_size=4, epoch=3, seed=0)
    solver.solve(dict(lb=[-100] * 2, ub=[100] * 2, minmax="min", fit_func=objective))
    assert len(log) == 16
    assert all(x @ x == score for x, score in log)


def test_callback_cannot_overwrite_population(algorithm):
    def objective(x):
        score = x[0]
        x[:] = -10
        return score

    solver = algorithm(population_size=3, epoch=3, seed=0)
    point, score = solver.solve(problem(objective))
    assert 0 <= point[0] == score <= 1
    assert np.all(solver.get_history()["current_best_list"] >= 0)


@pytest.mark.parametrize("direction,sign", [("min", 1), ("max", -1)])
@pytest.mark.parametrize("budget", [3, 4, 6])
def test_no_fictitious_winner_for_invalid_batch(algorithm, direction, sign, budget):
    best = sign * (2**53 + 1)
    values = iter([best, best + sign, np.nan, sign * np.inf, 0, sign])
    solver = algorithm(population_size=2, seed=0, max_evals=budget)
    _, score = solver.solve(problem(lambda x: next(values), direction))
    history = solver.get_history()
    assert solver.n_evals == budget
    assert solver.n_failures == min(budget - 2, 2)
    assert np.isnan(history["current_best_list"][0]).all()
    assert np.isnan(history["current_best_fitness_list"][0])
    assert history["global_best_fitness_list"][0] == best
    if budget <= 4:
        assert score == best
        assert solver.get_current_best_score() is None
        assert solver.get_current_best_solution() is None
        assert solver.history.get_current_best() == (None, None)
    else:
        assert score == solver.get_current_best_score() == 0
        assert solver.history.get_current_best()[1] == 0
        assert solver.get_current_best_solution() is not None


def test_failed_epoch_leaves_only_complete_rows(algorithm):
    scores = iter([10.0, 8.0])

    def objective(point):
        try:
            return next(scores)
        except StopIteration:
            raise RuntimeError("interrupted") from None

    solver = algorithm(epoch=5, population_size=1, seed=0)
    with pytest.raises(RuntimeError, match="interrupted"):
        solver.solve(dict(lb=[0], ub=[1], fit_func=objective, minmax="min"))
    assert solver.n_evals == 3
    assert solver.history.get_global_best()[1] == 8.0
    assert solver.get_history()["global_best_fitness_list"].tolist() == [8.0]
