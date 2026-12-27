import numpy as np
import pytest

from hyponic import ABC, ACO, CS, GA, GWO, IWPSO, PSO, SA

pytestmark = pytest.mark.unit


def problem(function, direction="min"):
    return {
        "fit_func": function,
        "lb": [-2.0, -1.0],
        "ub": [1.0, 3.0],
        "minmax": direction,
    }


@pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA])
@pytest.mark.parametrize("limit", [1, 9, 10, 11, 60, 100, None])
def test_budget_includes_initial_and_partial_populations(algorithm, limit):
    log = []

    def objective(x):
        log.append(x.copy())
        return x @ x

    solver = algorithm(epoch=5, population_size=10, seed=7, max_evals=limit)
    point, score = solver.solve(problem(objective))
    expected = min(limit or 60, 60)
    assert solver.n_attempts == solver.n_evals == len(log) == expected
    assert solver.n_failures == 0
    assert score == min(x @ x for x in log)
    assert score == point @ point
    assert len(solver.get_history()["epoch_time_list"]) == (expected - 1) // 10
    assert solver.history.get_global_best()[1] == score
    if limit is not None and limit <= 60:
        with pytest.raises(RuntimeError, match="budget"):
            solver._evaluate(point)
        assert solver.n_attempts == expected + 1
        assert solver.n_evals == len(log) == expected


@pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA, ABC, ACO, CS, SA, GWO])
def test_seed_replays_each_solve_without_using_global_rng(algorithm):
    def trace(solver):
        points = []

        def objective(x):
            points.append(x.copy())
            return x @ x

        solver.solve(problem(objective))
        assert solver.n_evals == len(points) == 12
        return np.array(points)

    solver = algorithm(
        epoch=12, max_evals=12, population_size=4, seed=43, mode="multithread"
    )
    np.random.seed(123)
    first = trace(solver)
    assert np.random.random() == np.random.RandomState(123).random()
    np.random.seed(456)
    np.testing.assert_array_equal(trace(solver), first)
    np.testing.assert_array_equal(
        trace(algorithm(epoch=12, max_evals=12, population_size=4, seed=43)), first
    )
    assert not np.array_equal(
        trace(algorithm(epoch=12, max_evals=12, population_size=4, seed=44)), first
    )


@pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA])
@pytest.mark.parametrize("direction", ["min", "max"])
def test_nonfinite_scores_cannot_win(algorithm, direction):
    scores = iter([np.nan, np.inf, -np.inf, 2.0])
    solver = algorithm(epoch=1, population_size=4, seed=0)
    _, score = solver.solve(problem(lambda x: next(scores, 2.0), direction))
    assert score == 2.0
    assert solver.n_evals == 8
    assert solver.n_failures == 3


@pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA])
def test_exception_is_charged_and_propagated(algorithm):
    def fail(x):
        raise LookupError("unavailable")

    solver = algorithm(max_evals=2)
    with pytest.raises(LookupError, match="unavailable"):
        solver.solve(problem(fail))
    assert solver.n_attempts == solver.n_evals == solver.n_failures == 1
    solver.solve(problem(np.sum))
    assert solver.n_evals == 2
    assert solver.n_failures == 0


@pytest.mark.parametrize(
    "settings", [{"max_evals": n} for n in (0, -1, 1.5, True)] + [{"seed": -1}]
)
def test_invalid_options_fail_before_any_call(settings):
    with pytest.raises(ValueError, match="seed|max_evals"):
        PSO(**settings).solve(problem(lambda x: pytest.fail("unexpected evaluation")))


@pytest.mark.parametrize("algorithm", [ABC, ACO, CS, GWO, SA])
def test_individual_updates_stop_at_the_exact_call_limit(algorithm):
    for limit in (1, 3, 4, 5, 9, 13, 23):
        solver = algorithm(epoch=23, population_size=4, max_evals=limit, seed=10)
        values = []

        def objective(x):
            values.append(x.copy())
            score = x @ x
            x.fill(np.nan)
            return score

        point, score = solver.solve(problem(objective))
        assert solver.n_attempts == solver.n_evals == len(values) == limit
        assert solver.n_failures == 0
        assert score == min(x @ x for x in values) == point @ point
        assert solver.history.get_global_best()[1] == score
        assert bool(solver.history.epoch) == (limit > 4)
        assert np.isfinite(solver.coords).all()


@pytest.mark.parametrize("algorithm", [ABC, ACO, CS, GWO, SA])
def test_individual_update_errors_and_reuse(algorithm):
    solver = algorithm(population_size=3, seed=9, max_evals=5)
    scores = iter([1, 2])
    with pytest.raises(StopIteration):
        solver.solve(problem(lambda x: next(scores)))
    assert solver.n_evals == 3 and solver.n_failures == 1
    assert solver.get_best_solution() is solver.get_best_score() is None
    with pytest.raises(ValueError, match="No finite"):
        solver.solve(problem(lambda x: np.nan))
    assert solver.n_evals == solver.n_failures == 3
    scores = iter([2**60 + 1, 2**60, np.inf, np.nan, -np.inf])
    _, score = solver.solve(problem(lambda x: next(scores)))
    assert score == 2**60 and solver.n_failures == 3
    assert solver.n_evals == 5
    with pytest.raises(RuntimeError, match="budget"):
        solver._evaluate(solver.get_best_solution())
    assert solver.n_attempts == 6 and solver.n_evals == 5
