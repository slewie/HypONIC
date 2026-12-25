import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

import hyponic as hp


@pytest.mark.unit
def test_discrete_types_and_mapping_endpoints():
    # Converting this pair to a NumPy array would turn 1 into a string.
    choice = hp.Discrete([1, "auto"])
    assert choice.get_value(0) == 1
    assert choice.get_value(1) == "auto"

    values = [None, 1, "auto", True, (2, 3)]
    space = hp.Space({"kind": values, "x": (-3, 5)})
    for index, value in enumerate(values):
        assert space.map_to_original_space([index, 0])["kind"] is value
    low, high = space.bounds
    assert space.map_to_original_space(low) == {"kind": None, "x": -3}
    assert space.map_to_original_space(high) == {"kind": (2, 3), "x": 5}
    decode, bounds = space.get_continuous_mappings(scales=2, origins=0)["x"]
    assert [decode(v) for v in bounds] == [-3, 5]
    with pytest.raises(ValueError, match="Unknown"):
        space.get_continuous_mappings(scales={"typo": 1})
    with pytest.raises(ValueError, match="one coordinate"):
        space.map_to_original_space([1])


@pytest.mark.unit
@pytest.mark.parametrize(
    "spec",
    [{}, {"x": []}, {"": [1]}, {"x": (3, 2)}, {"x": (0, np.inf)}, {"x": (np.nan, 0)}],
)
def test_bad_space(spec):
    with pytest.raises(ValueError):
        hp.Space(spec)


@pytest.mark.unit
@pytest.mark.parametrize(
    "algorithm", [hp.GA, hp.PSO, hp.IWPSO, hp.ABC, hp.ACO, hp.SA, hp.CS, hp.GWO]
)
def test_optimizer_parameter_validation(algorithm):
    with pytest.warns(DeprecationWarning, match="population_size"):
        assert algorithm(pop_size=7).population_size == 7
    with pytest.raises(TypeError, match="population_size"):
        algorithm(population_size=10, pop_size=5)
    with pytest.raises(TypeError, match="typo"):
        algorithm(typo=42)


@pytest.mark.integration
def test_unknown_model_parameter_rejected_before_fit():
    search = hp.HypONIC(DecisionTreeRegressor(), [[1], [2]], [1, 2])
    with pytest.raises(ValueError, match="max_dept"):
        search.optimize({"max_dept": [2]})
    assert search.n_fits_ == 0


@pytest.mark.unit
@pytest.mark.parametrize("algorithm", [hp.GA, hp.PSO, hp.IWPSO])
@pytest.mark.parametrize("patience", [1, 2])
def test_stopping_counts_epochs_since_last_improvement(algorithm, patience):
    # Three improvements followed by a plateau.
    scores = iter([4, 3, 2, 1, 2, 3])
    solver = algorithm(epoch=10, population_size=1, early_stopping=patience, seed=2)
    point, score = solver.solve(
        dict(lb=[0], ub=[1], minmax="min", fit_func=lambda x: next(scores))
    )
    history = solver.get_history()
    assert all(len(v) == 3 + patience for v in history.values())
    assert score == history["global_best_fitness_list"][-1] == 1
    assert history["current_best_fitness_list"][-1] == 1 + patience
    np.testing.assert_array_equal(history["global_best_list"][-1], point)
    assert solver.n_evals == 4 + patience


@pytest.mark.integration
def test_restore_best_params_from_history():
    search = hp.HypONIC(
        DecisionTreeRegressor(),
        np.arange(12)[:, None],
        np.ones(12),
        early_stopping=1,
        population_size=2,
        cv=2,
        seed=1,
    )
    params, score = search.optimize({"max_depth": [None, 2, 5]})
    point, recorded = search.optimizer.history.get_global_best()
    assert search.space_.map_to_original_space(point) == params
    assert score == recorded == 0
    assert search.n_fits_ == 8


@pytest.mark.integration
def test_automatic_logistic_space_uses_supported_parameter_names():
    from sklearn.linear_model import LogisticRegression

    from hyponic.config.sklearn_models import default_space

    estimator = LogisticRegression()
    params = default_space(estimator)
    assert params.keys() <= estimator.get_params().keys()
    key = "alpha" if "alpha" in estimator.get_params() else "C"
    assert key in params
