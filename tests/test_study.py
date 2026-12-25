import numpy as np
import pytest

import hyponic as hp

pytestmark = pytest.mark.unit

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
    study.tell(second.id, status="cancelled", started_at=0.0)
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


def test_snapshot_of_supplied_space():
    choice = hp.Choice([{"value": 10}])
    study = hp.Study({"x": choice}, seed=4, max_evals=1)
    trial = study.ask()[0]
    study.tell(trial.id, trial.params["x"]["value"])
    choice.values[0]["value"] = 20
    assert study.result.best_params == trial.params
    study.space.dimensions["x"].values[0]["value"] = 30
    study.result.best_params["x"]["value"] = 40
    assert study.result.best_params == trial.params


def test_cancel_before_dispatch_counts_proposals_and_calls_separately():
    study = hp.Study(SPACE, max_evals=2, seed=7)
    a, b = study.ask(2)
    study.tell(a.id, status="cancelled", cost=0)
    study.tell(b.id, 4)
    assert len(study.trials) == 2
    assert study.result.n_evals == 1
    assert study.result.n_failures == 0


def test_cancelled_and_failed_slots_with_explicit_execution_status():
    study = hp.Study(SPACE, max_evals=4, seed=7)
    a, b, c, d = study.ask(4)
    study.tell(a.id, status="cancelled", evaluated=True, cost=0)
    study.tell(b.id, status="failed", evaluated=False, cost=0)
    with pytest.raises(ValueError, match="evaluated"):
        study.tell(c.id, 4, evaluated=False)
    study.tell(c.id, 4)
    study.tell(d.id, status="cancelled", cost=2)
    assert study.result.n_evals == 3 and study.result.n_failures == 2


def test_space_is_snapshotted_before_first_proposal():
    original = hp.Space({"v": [{"k": 3}]})
    study = hp.Study(original, max_evals=1)
    original.dimensions["v"].values[0]["k"] = 9
    assert study.ask()[0].params == {"v": {"k": 3}}
