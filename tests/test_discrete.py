import pytest

from hyponic import Journal, Measurement, Study
from hyponic.journal import encode

pytestmark = pytest.mark.unit
SPACE = {"x": [0, 1], "y": [1, 2, 3]}
VERSIONS = dict(data="1", model="1", evaluator="1")


@pytest.mark.parametrize("method", ["ga", "pso", "iwpso", "random"])
def test_unique_partial_batch_and_feedback(method):
    study = Study(
        SPACE, method=method, population_size=4, max_evals=10, seed=8, unique=True
    )
    for count in (4, 2):
        batch = study.ask(10)
        assert len(batch) == count
        assert not study.ask() and not study.done
        for t in reversed(batch):
            study.tell(t.id, sum(t.params.values()))
    assert study.done and study.result.n_evals == 6
    assert len({encode(t.params) for t in study.trials}) == 6
    assert study.result.best_params == {"x": 0, "y": 1}


def test_types_composites_and_sparse_product():
    study = Study(
        {"x": [1, True, (1, 2), [1, 2], [1, 2], {"a": 1}]}, seed=1, unique=True
    )
    assert study.run(lambda p: 0).n_evals == 5
    with pytest.raises(ValueError, match="discrete"):
        Study({"x": (1, 2)}, unique=True)
    assert Study({"x": [0]}, unique=True).run(lambda p: 0).n_evals == 1
    study = Study({str(i): [1, 2] for i in range(100)}, unique=True, max_evals=3)
    assert study.run(lambda p: 1).n_evals == 3


def test_replay_deduplication_repeat_and_reservations(tmp_path):
    opts = dict(
        method="ga",
        max_evals=10,
        seed=9,
        unique=True,
        population_size=4,
        initial=[{"y": 1, "x": 1}] * 3,
    )

    def open_log():
        return Journal(
            tmp_path / "study",
            versions=VERSIONS,
            max_cost=10,
            cost_bound=1,
            deterministic=True,
        )

    with open_log() as j:
        s = Study(SPACE, journal=j, **opts)
        (t,) = s.ask()
        s.tell(t.id, Measurement(4, 1))
        (r,) = s.ask(repeat=True)
        assert r.params == t.params and r.source == "repeat"
        s.tell(r.id, Measurement(3, 1))
        a, b = s.ask(3)
        assert a.source == "duplicate"
        s.tell(b.id, status="failed", cost=1)
    with open_log() as j:
        s = Study(SPACE, journal=j, **opts)
        assert j.budget.reserved == 1 and not s.ask()
        s.reconcile(lambda t: Measurement(2, 1))
        assert not s.tell(a.id, 0, cost=1)
        result = s.run(lambda p: Measurement(1, 1))
        assert (
            result.n_evals == 7 and result.n_failures == 1 and j.budget.confirmed == 7
        )
    with open_log() as j:
        assert Study(SPACE, journal=j, **opts).trials == s.trials
    with open_log() as j, pytest.raises(ValueError, match="Incompatible"):
        Study(SPACE, journal=j, **dict(opts, unique=False))


def test_local_neighbors_and_balanced_start():
    from hyponic.optimizers.discrete import neighbors

    assert set(neighbors((0, 1, 0), ((0,), (0, 1, 2), (0, 1)))) == {
        (0, 0, 0),
        (0, 2, 0),
        (0, 1, 1),
    }
    s = Study(
        {"a": range(5), "pair": [(1, 1), (2, 2)]},
        method="local",
        seed=3,
        max_evals=10,
        population_size=5,
        startup="balanced",
    )
    s.run(lambda p: p["a"])
    assert {t.params["a"] for t in s.trials[:5]} == set(range(5))
    assert all(t.source == "neighbor" for t in s.trials[5:])
    assert len({encode(t.params) for t in s.trials}) == 10
    assert s.trials[5].parents == (
        next(t.id for t in s.trials[:5] if t.params["a"] == 0),
    )


def test_failed_starts_short_and_tied_batches():
    s = Study(SPACE, method="local", seed=9, population_size=2, max_evals=7)
    for t in s.ask(2):
        s.tell(t.id, status="failed")
    assert s.run(lambda p: 3).n_failures == 2
    assert s.trials[2].source == "fallback" and len(s.trials) == 6
    s = Study(SPACE, method="local", max_evals=1, initial=[{"x": 0, "y": 1}] * 3)
    assert s.run(lambda p: 1).n_evals == 1


def test_local_restart_mid_generation(tmp_path):
    opts = dict(method="local", max_evals=6, seed=5, population_size=2)
    full = Study(SPACE, **opts)
    full.run(lambda p: 1)
    with Journal(tmp_path / "local", versions=VERSIONS) as j:
        s = Study(SPACE, journal=j, **opts)
        for t in s.ask(2):
            s.tell(t.id, 1)
        a, b = s.ask(2)
        s.tell(b.id, 1)
    with Journal(tmp_path / "local", versions=VERSIONS) as j:
        s = Study(SPACE, journal=j, **opts)
        s.tell(a.id, 1)
        s.run(lambda p: 1)

        def path(study):
            return [(t.params, t.parents, t.source) for t in study.trials]

        assert path(s) == path(full)
