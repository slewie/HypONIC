from itertools import product

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

import hyponic as hp


@pytest.mark.unit
@pytest.mark.parametrize("method", ["iwpso", "pso", "ga", "random", hp.Random])
def test_seeded_minimize_replays_a_mixed_space(method):
    def run():
        log = []

        def loss(cfg):
            log.append(cfg)
            return (cfg["x"] - 0.3) ** 2 + (cfg["choice"] is None)

        result = hp.minimize(
            loss,
            {"x": hp.Float(-1, 1), "choice": hp.Choice([1, None])},
            method=method,
            seed=7,
            population_size=3,
            max_evals=37,
        )
        assert len(log) == result.n_evals == 37
        assert result.best_params in log
        assert result.best_value == loss(result.best_params)
        assert result.n_failures == 0
        return result, log

    assert run() == run()


@pytest.mark.unit
@pytest.mark.parametrize("budget", [1, 8, 9, 20])
def test_random_stops_at_grid_exhaustion(budget):
    def run():
        log = []

        def loss(cfg):
            log.append((cfg["x"], cfg["y"]))
            return (cfg["x"] - 1) ** 2 + (cfg["y"] != "auto")

        result = hp.minimize(
            loss,
            hp.Space({"x": range(3), "y": [None, "auto", 2]}),
            method="random",
            seed=5,
            population_size=4,
            max_evals=budget,
        )
        assert len(set(log)) == len(log) == result.n_evals == min(budget, 9)
        if budget >= 9:
            assert set(log) == set(product(range(3), [None, "auto", 2]))
            assert result.best_params == {"x": 1, "y": "auto"}
            assert result.best_value == 0
        return log

    assert run() == run()


@pytest.mark.unit
def test_constant_continuous_axes_and_duplicate_choices():
    space = {"fixed": (1, 1), "a": [1, True, 1, "1"]}
    result = hp.minimize(lambda cfg: 0, space, method="random", seed=1)
    assert result.n_evals == 3
    result = hp.minimize(lambda cfg: 0, space, method="random", replace=True, seed=1)
    assert result.n_evals == 100


@pytest.mark.unit
def test_large_grid_is_sampled_lazily():
    space = {str(i): range(10) for i in range(25)}
    result = hp.minimize(
        lambda cfg: sum(cfg.values()), space, method="random", max_evals=3
    )
    assert result.n_evals == 3


@pytest.mark.integration
def test_finite_model_search_reuses_solver_and_maximizes():
    X = np.arange(30)[:, None]
    search = hp.HypONIC(
        DecisionTreeClassifier(random_state=7),
        X,
        X[:, 0] % 2,
        "accuracy",
        hp.Random,
        max_evals=20,
        seed=7,
        population_size=3,
        cv=2,
    )
    for size in (2, 9):
        params, score = search.optimize({"max_depth": range(1, size + 1)})
        assert search.optimizer.n_evals == size
        assert search.n_fits_ == 2 * size
        assert score == max(search.cv_results_["mean_test_score"])
        assert params == search.cv_results_["params"][search.best_index_]


@pytest.mark.unit
def test_short_api_rejects_bad_options_before_calling_objective():
    def unexpected(cfg):
        pytest.fail("unexpected evaluation")

    for options in ({"max_evals": 0}, {"method": "typo"}, {"minmax": "max"}):
        with pytest.raises(ValueError):
            hp.minimize(unexpected, {"x": (0, 1)}, **options)


@pytest.mark.unit
def test_mutable_choices_are_isolated():
    choices = [{"x": 1}, {"x": 2}]

    def objective(config):
        score = config["choice"]["x"]
        config["choice"]["x"] = -1
        return score

    result = hp.minimize(
        objective, {"choice": choices}, method="random", seed=0, max_evals=2
    )
    assert result.best_params["choice"]["x"] == result.best_value == 1
    assert choices == [{"x": 1}, {"x": 2}]
