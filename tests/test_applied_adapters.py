import numpy as np
import optuna
import pytest

import hyponic as hp
from benchmarks.applied import adapters as a
from benchmarks.applied.protocol import METHODS, TASKS

pytestmark = pytest.mark.integration
TASK = TASKS[1]


def measure(params):
    return dict(params=params, score=float(sum(params.values())), folds=[])


@pytest.mark.parametrize("method", METHODS)
def test_equal_starts_direction_and_partial(method):
    run = a.search(TASK, method, 15, measure, budget=20)
    rows = run["rows"]
    assert [r["id"] for r in rows] == list(range(1, 21))
    assert [r["feedback"] for r in rows] == [0] * 10 + [10] * 10
    assert sum(r["feedback_ready"] for r in rows) == (0 if method == "Random" else 10)
    assert run["winner"] == np.argmin([r["score"] for r in rows]) + 1
    np.testing.assert_allclose(
        [r["point"] for r in rows[:10]],
        np.random.default_rng(15).uniform(-1, 1, (10, 3)),
        atol=1e-14,
        rtol=0,
    )
    if method == "DE":
        with pytest.raises(ValueError):
            a.search(TASK, method, 15, measure, budget=23)
    else:
        assert len(a.search(TASK, method, 15, measure, budget=23)["rows"]) == 23


@pytest.mark.parametrize("method", METHODS)
def test_no_start_and_repeats(method):
    def failed(p):
        return dict(params=p, score=None, folds=[])

    run = a.search(TASK, method, 321, failed)
    assert (
        run["winner"] is None and len(run["rows"]) == 10 and run["status"] == "no_start"
    )
    run = a.search(TASK, method, 321, lambda p: dict(params=p, score=1, folds=[]))
    assert run["winner"] == 1
    if method == "DE":
        assert run["status"] == "converged" and len(run["rows"]) == 20
    else:
        assert len(run["rows"]) == 60
    if method == "Local":
        assert len({tuple(r["point"]) for r in run["rows"]}) == 60


@pytest.mark.parametrize("cls", [hp.ACO, hp.GWO, hp.Random])
@pytest.mark.parametrize("budget", [20, 23, 60, 120])
def test_native_trace_with_independent_tail(cls, budget):
    method = cls.__name__
    solver = cls(seed=81, epoch=budget, max_evals=budget, population_size=10)
    trace = []

    def objective(x):
        trace.append(x)
        return measure(TASK.decode(x))["score"]

    solver.initialize(dict(lb=[-1] * 3, ub=[1] * 3, fit_func=objective, minmax="min"))
    solver.rng = np.random.default_rng(a.stream(81, method))
    for epoch in range((budget - 1) // 10):
        solver.evolve(epoch)
    rows = a.search(TASK, method, 81, measure, budget=budget)["rows"]
    np.testing.assert_array_equal(trace, [r["point"] for r in rows])
    assert len({a.stream(81, m) for m in METHODS}) == len(METHODS)


def test_tpe_failures_delay_feedback(monkeypatch):
    events = []
    original = optuna.Study.tell

    def tell(self, trial, *args, **kwargs):
        events.append(("tell", trial.number))
        return original(self, trial, *args, **kwargs)

    monkeypatch.setattr(optuna.Study, "tell", tell)

    def objective(p):
        row = measure(p)
        if not events:
            row["score"] = None
        events.append(("call", None))
        return row

    rows = a.search(TASK, "TPE", 11, objective, budget=30)["rows"]
    for batch in range(3):
        assert events[batch * 20 : batch * 20 + 20] == [("call", None)] * 10 + [
            ("tell", batch * 10 + i) for i in range(10)
        ]
    assert [r["feedback_ready"] for r in rows] == [False] * 20 + [True] * 10


@pytest.mark.parametrize("task", TASKS)
def test_real_second_batch_responds_to_feedback(task):
    probe = a.feedback_probe(task)
    assert probe["Random"] == probe["TPE with one FAIL"] == 0
    assert all(probe[m] > 0 for m in METHODS if m != "Random")


def test_feedback_blind_local_fails_probe(monkeypatch):
    def repeat(initial, bounds, budget, call, key):
        for i in range(budget):
            call(initial[min(i, 9)])

    monkeypatch.setattr(a, "_local", repeat)
    with pytest.raises(ValueError, match="feedback for Local"):
        a.feedback_probe(TASK)


def test_bad_initial_draw_aborts_before_call(monkeypatch):
    monkeypatch.setattr(a, "population", lambda *args: np.zeros((10, 3)))
    with pytest.raises(ValueError, match="initial"):
        a.search(TASK, "ACO", 15, lambda _: pytest.fail())
