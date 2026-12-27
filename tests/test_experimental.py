"""Check experimental optimizers against every objective call, including initialization."""

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

import hyponic as hp

ALGORITHMS = [hp.ABC, hp.ACO, hp.SA, hp.GWO, hp.CS]


@pytest.mark.unit
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("size", [1, 5])
def test_best_pair_matches_call_log_in_both_directions(algorithm, size):
    solver = algorithm(epoch=4, population_size=size)
    for direction, choose in [("min", min), ("max", max)]:
        for seed in range(10):
            solver.seed = seed
            log = []

            def objective(x):
                assert np.all((-1 <= x) & (x <= 1))
                score = x[0] - x[1]
                log.append((x.copy(), score))
                return score

            point, score = solver.solve(
                dict(lb=[-1, -1], ub=[1, 1], minmax=direction, fit_func=objective)
            )
            expected, value = choose(log, key=lambda row: row[1])
            assert score == value
            np.testing.assert_array_equal(point, expected)
            count = len(log)
            assert solver.get_current_best_score() == choose(solver.fitness)
            scores = solver.get_history()["global_best_fitness_list"]
            assert scores[-1] == value
            assert list(scores) == sorted(scores, reverse=direction == "min")
            assert len(log) == count


@pytest.mark.unit
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("direction,sign", [("min", 1), ("max", -1)])
def test_initial_winner_survives_discarded_population(algorithm, direction, sign):
    options = {hp.ABC: {"limits": 1}, hp.CS: {"pa": 1}}.get(algorithm, {})
    solver = algorithm(epoch=3, population_size=4, **options)
    log = []

    def objective(x):
        log.append(x.copy())
        return -sign if len(log) == 1 else 0

    with np.errstate(divide="raise", invalid="raise"):
        point, value = solver.solve(
            dict(lb=[0], ub=[1], minmax=direction, fit_func=objective)
        )
    np.testing.assert_array_equal(point, log[0])
    assert value == -sign


@pytest.mark.integration
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_negative_sklearn_scorer_selects_largest_value(algorithm):
    X = np.arange(12.0)[:, None]
    search = hp.HypONIC(
        DummyRegressor(strategy="constant"),
        X,
        np.zeros(len(X)),
        scoring="neg_mean_squared_error",
        cv=3,
        optimizer=algorithm,
        population_size=4,
        epoch=5,
        seed=17,
        max_evals=7,
    )
    params, value = search.optimize({"constant": (0.0, 2.0)})
    assert value == max(search.cv_results_["mean_test_score"])
    assert params == search.cv_results_["params"][search.best_index_]
    assert search.n_fits_ == 3 * len(search.cv_results_["params"]) == 21
    assert search.optimizer.n_evals == 7
