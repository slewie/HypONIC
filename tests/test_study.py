import numpy as np
import pytest

import hyponic as hp

SPACE = {"x": (-2, 2), "y": [1, 2, 3]}


def loss(params):
    return params["x"] ** 2 + params["y"]


@pytest.mark.parametrize("method", ["pso", "iwpso", "ga", "random"])
def test_feedback_order_and_serial_path(method):
    settings = {"method": method, "max_evals": 11, "seed": 7, "population_size": 4}
    a = hp.Study(SPACE, **settings)
    b = hp.Study(SPACE, **settings)
    for count in (4, 4, 3):
        left = a.ask(20)
        right = b.ask(2) + b.ask(2)
        assert left == right and len(left) == count
        assert a.ask() == []
        for trial in left:
            assert a.tell(trial.id, loss(trial.params))
        for trial in reversed(right):
            assert b.tell(trial.id, loss(trial.params))
            assert not b.tell(trial.id, -1000)
    assert a.done and b.done and not b.ask()
    assert a.trials == b.trials
    assert a.result == b.result == hp.minimize(loss, SPACE, **settings)
    assert a.result.n_evals == 11

    # Compare against the low-level, synchronous optimizer on the same coordinates.
    space = hp.Space(SPACE)
    low, high = space.bounds
    solver = getattr(hp, method.upper() if method != "random" else "Random")(
        max_evals=11, population_size=4, seed=7
    )
    trace = []

    def objective(point):
        trace.append(space.map_to_original_space(point))
        return loss(trace[-1])

    solver.solve(
        {"lb": low, "ub": high, "minmax": "min", "space": space, "fit_func": objective}
    )
    assert trace == [trial.params for trial in a.trials]


def test_barrier_and_failures():
    study = hp.Study(SPACE, max_evals=5, population_size=3)
    with pytest.raises(KeyError):
        study.tell(0, 3)
    with pytest.raises(ValueError):
        study.ask(0)
    with pytest.raises(RuntimeError):
        _ = study.result
    first, second = study.ask(2)
    study.tell(second.id, status="cancelled")
    (third,) = study.ask(8)
    study.tell(third.id, status="failed", error="missing")
    assert not study.ask(1)
    with pytest.raises(ValueError):
        study.tell(first.id, status="typo")
    study.tell(first.id, 2**60 + 1)
    a, b = study.ask(10)
    study.tell(b.id, np.nan)
    study.tell(a.id, 2**60)
    assert study.result == hp.SearchResult(a.params, 2**60, 5, 3)
    assert study.trials[second.id].status == "cancelled"
    assert study.trials[b.id].status == "failed"
    assert not study.tell(b.id, 0)


def test_ties_and_mutable_parameters():
    study = hp.Study({"v": [{"a": 0}, {"a": 1}]}, max_evals=2, seed=17, method="random")
    a, b = study.ask(2)
    a.params["v"]["a"] = 42
    study.tell(b.id, 1)
    study.tell(a.id, 1)
    assert study.result.best_params == study.trials[0].params
    assert study.result.best_params != a.params


def test_all_invalid_and_early_stopping():
    study = hp.Study(SPACE, max_evals=5, population_size=1)
    study.tell(study.ask()[0].id, status="failed")
    assert study.done
    with pytest.raises(ValueError, match="No finite"):
        _ = study.result
    result = hp.minimize(lambda _: 1, SPACE, population_size=3, early_stopping=2)
    assert result.n_evals == 9
