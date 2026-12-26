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


def constrained(params):
    x = params["x"]
    return Measurement(x, 2, (100 - x, 1.0))


def test_feasible_boundary_and_replay(tmp_path):
    opts = dict(
        method="local",
        population_size=2,
        seed=12,
        limits=(98, 1),
        scales=(10, 0.01),
        forbidden=[{"x": 3}],
        max_evals=8,
    )

    def search(journal=None):
        return Study({"x": range(5)}, journal=journal, **opts)

    with Journal(
        tmp_path / "cost", versions=VERSIONS, deterministic=True, cost_bound=2
    ) as j:
        s = search(j)
        result = s.run(constrained)
        assert s.excluded == 1 and result.n_evals == 4 and result.best_value == 2
        assert j.budget.confirmed == 8 and result.n_failures == 0
    with Journal(
        tmp_path / "cost", versions=VERSIONS, deterministic=True, cost_bound=2
    ) as j:
        assert search(j).trials == s.trials
    with Journal(
        tmp_path / "cost",
        versions=VERSIONS,
        deterministic=True,
        cost_bound=2,
        run_id="cache",
    ) as j:
        cached = search(j)
        outcome = cached.run(constrained)
        assert outcome.n_evals == 0 and outcome.best_value == 2
        assert [t.constraints for t in s.trials] == [
            t.constraints for t in cached.trials
        ]
    with Journal(
        tmp_path / "cost", versions=VERSIONS, deterministic=True, cost_bound=2
    ) as j:
        with pytest.raises(ValueError, match="Incompatible"):
            Study({"x": range(5)}, journal=j, **dict(opts, limits=(97, 1)))
    direct = search()
    assert direct.run(constrained) == result
    process = search()
    assert process.run(constrained, backend="process", n_workers=2) == result
    assert [t.violation for t in process.trials] == [t.violation for t in s.trials]


def test_no_feasible_and_missing_telemetry():
    opts = dict(method="local", max_evals=4, population_size=2)
    s = Study({"x": range(4)}, limits=(0, 0), scales=(1, 10), **opts)
    a, b = s.ask(2)
    s.tell(a.id, 0, constraints=(2, 0))
    s.tell(b.id, 100, constraints=(0, 10))
    c, d = s.ask(2)
    assert c.parents == (b.id,) and s.trials[b.id].violation == 1
    s.tell(c.id, 1, constraints=(float("nan"), 1), cost=3)
    s.tell(d.id, 2, cost=1)
    assert s.result.best_params is None and s.result.n_failures == 2
    assert s.trials[c.id].violation is None and s.trials[c.id].cost == 3
    assert Study({"x": [1]}, forbidden=[{"x": 1}], **opts).run(lambda _: 0).n_evals == 0
    with pytest.raises(ValueError, match="scale"):
        Study(SPACE, limits=(0,), scales=(0,), **opts)


def test_constraint_unit_changes_preserve_search():
    paths = []
    for factor in (1, 1024):
        s = Study(
            {"x": range(5)},
            method="local",
            seed=3,
            limits=(factor,),
            scales=(factor,),
            population_size=2,
            initial=[{"x": 4}, {"x": 3}],
        )
        s.run(lambda p: Measurement(5 - p["x"], 1, (p["x"] * factor,)))
        paths.append([(t.params, t.violation, t.parents) for t in s.trials])
    assert paths[0] == paths[1]


def test_whole_category_crossover_and_mutation():
    from random import Random

    from hyponic.optimizers.discrete import offspring

    rng = Random(1)
    axes = ((0, 1, 2), (0, 1), (0,))
    a, b = (0, 0, 0), (1, 1, 0)
    for _ in range(50):
        child = offspring(a, b, axes, rng, crossover=True, mutation=0)
        assert all(x in (i, j) for x, i, j in zip(child, a, b))
        child = offspring(a, b, axes, rng, crossover=False, mutation=1)
        assert sum(x != i for x, i in zip(child, a)) == 1 and child[-1] == 0


def test_genetic_parent_archive_and_partial_batch():
    space = {"x": range(3), "sizes": [(1, 1), (2, 2), (4, 2)]}

    def trace():
        study = Study(
            space,
            method="discrete_ga",
            seed=28,
            population_size=3,
            max_evals=8,
            limits=(0,),
            crossover=False,
        )
        study.run(lambda t: Measurement(5, 1, (int(t.id < 3),)), pass_trial=True)
        assert study.result.n_evals == 8 and study.result.best_value == 5
        assert len({encode(t.params) for t in study.trials}) == 8
        for t in study.trials:
            if t.source == "offspring":
                (a,) = t.parents
                assert (
                    a < t.id
                    and sum(v != study.trials[a].params[k] for k, v in t.params.items())
                    == 1
                )
        return [(t.params, t.parents) for t in study.trials]

    assert trace() == trace()
    assert Study({"x": [1]}, method="discrete_ga").run(lambda p: 3).n_evals == 1


def test_rank_control_and_no_mutation():
    for method in ("ga", "rank_ga", "discrete_ga"):
        opts = {"mutation": 0} if method == "discrete_ga" else {}
        s = Study(
            {"x": range(8)},
            method=method,
            seed=5,
            max_evals=5,
            unique=True,
            population_size=2,
            initial=[{"x": 0}, {"x": 2}],
            **opts,
        )
        assert s.run(lambda p: p["x"]).best_value == 0
        assert [t.params["x"] for t in s.trials[:2]] == [0, 2]
        if method == "discrete_ga":
            assert all(t.source == "fallback" for t in s.trials[2:])


@pytest.mark.parametrize("budget", [1, 5, 10, 17, 20])
def test_shared_budget_and_component_extremes(budget):
    def trace(method, **opts):
        s = Study(
            {"x": range(5), "y": range(5)},
            method=method,
            seed=5,
            population_size=5,
            max_evals=budget,
            **opts,
        )
        s.run(lambda p: Measurement(sum(p.values()), 2))
        assert len({encode(t.params) for t in s.trials}) == budget
        assert sum(t.cost for t in s.trials) == budget * 2
        return [(t.params, t.parents, t.source) for t in s.trials]

    assert trace("local") == trace("memetic", local_slots=5)
    assert trace("discrete_ga") == trace("memetic", local_slots=0)
    mixed = trace("memetic")
    if budget >= 10:
        assert all(r[2] == "neighbor" for r in mixed[5:7])


def test_transfer_spare_slots_and_resume(tmp_path):
    opts = dict(
        method="memetic",
        seed=6,
        population_size=5,
        max_evals=17,
        mutation=0,
        crossover=False,
    )
    space = {"id": range(20)}
    s = Study(space, **opts)
    result = s.run(lambda p: p["id"])
    assert all(t.source == "neighbor" for t in s.trials[5:])
    with Journal(tmp_path / "mixed", versions=VERSIONS) as j:
        first = Study(space, journal=j, **opts)
        for _ in range(7):
            (t,) = first.ask()
            first.tell(t.id, t.params["id"])
    with Journal(tmp_path / "mixed", versions=VERSIONS) as j:
        rest = Study(space, journal=j, **opts)
        assert rest.run(lambda p: p["id"]) == result
        assert [(t.params, t.parents) for t in rest.trials] == [
            (t.params, t.parents) for t in s.trials
        ]


@pytest.mark.parametrize(
    "method",
    ["local", "random", "ga", "rank_ga", "discrete_ga", "memetic", "pso", "iwpso"],
)
def test_repeat_in_short_batch_keeps_unseen_points(tmp_path, method):
    def journal():
        return Journal(tmp_path / "short", versions=VERSIONS, cost_bound=1, max_cost=11)

    def study(log, limit=11):
        return Study(
            {"x": range(3)},
            seed=1,
            unique=True,
            method=method,
            population_size=5,
            max_evals=limit,
            journal=log,
        )

    def issue(s):
        for retry in (False, True, False):
            (t,) = s.ask(repeat=retry)
            s.tell(t.id, Measurement(-t.params["x"], 1))

    with journal() as j:
        s = study(j)
        issue(s)
        assert not s.done
    with journal() as j:
        s = study(j)
        result = s.run(lambda p: Measurement(-p["x"], 1))
        assert result.n_evals == j.budget.confirmed == 4 and result.best_value == -2
        assert s.trials[1].source == "repeat"
    uninterrupted = study(None, 5)
    issue(uninterrupted)
    assert uninterrupted.run(lambda p: -p["x"]) == result
    assert [t.params for t in s.trials] == [t.params for t in uninterrupted.trials]


def test_short_late_batch_repeated_until_budget():
    s = Study({"x": range(7)}, method="local", seed=3, population_size=5, max_evals=9)
    for t in s.ask(5):
        s.tell(t.id, t.params["x"])
    pending = s.ask(3, repeat=True)
    assert len(pending) == 3
    for t in reversed(pending):
        s.tell(t.id, 0)
    assert s.run(lambda p: 0).n_evals == 9
    assert s.trials[-1].source == "neighbor"


def test_random_starts_and_exclusions_preserve_permutation(tmp_path):
    opts = dict(method="random", seed=0, max_evals=10, population_size=2)
    for initial, forbidden in (
        ([0], []),
        ([], [0]),
        ([0, 0], [1]),
        ([0, 2], [0, 1, 2]),
    ):
        s = Study(
            {"x": range(4)},
            **opts,
            initial=[{"x": v} for v in initial],
            forbidden=[{"x": v} for v in forbidden],
        )
        r = s.run(lambda p: abs(p["x"] - 1))
        assert sorted(t.params["x"] for t in s.trials) == sorted(
            set(range(4)) - set(forbidden)
        )
        assert r.n_evals == 4 - len(forbidden)
    for run, calls in (("original", 3), ("original", 3), ("cached", 0)):
        with Journal(
            tmp_path / "perm", versions=VERSIONS, run_id=run, deterministic=True
        ) as j:
            s = Study(
                {"x": range(4)},
                journal=j,
                initial=[{"x": 3}],
                forbidden=[{"x": 0}],
                **opts,
            )
            assert s.run(lambda p: p["x"]).n_evals == calls
            assert sorted(t.params["x"] for t in s.trials) == [1, 2, 3]
    assert (
        Study({"x": [1, 2]}, forbidden=[{"x": 2}], replace=True, **opts)
        .run(lambda p: 0)
        .n_evals
        == 10
    )
    with pytest.raises(ValueError, match="replace"):
        Study({"x": [1, 2]}, unique=True, replace=True, **opts)
    legacy = Study({"x": range(4)}, **opts)
    legacy.run(lambda p: 0)
    assert [t.params["x"] for t in legacy.trials] == [1, 2, 3, 0]


def test_exact_limits_cache_and_scaled_excess(tmp_path):
    import numpy as np

    big = 2**53
    opts = dict(method="local", seed=6, limits=(big, 0), scales=(1, 1e200), max_evals=3)

    def loss(p):
        return Measurement(
            p["x"], 1, [(np.uint64(big + 1), 0), (big, 1e-200), (big, 0)][p["x"]]
        )

    for run, calls in (("original", 3), ("original", 3), ("cache", 0)):
        with Journal(
            tmp_path / "exact", versions=VERSIONS, run_id=run, deterministic=True
        ) as j:
            s = Study({"x": range(3)}, journal=j, **opts)
            result = s.run(loss)
            assert result.best_value == 2 and result.n_evals == calls
            by_x = {t.params["x"]: t for t in s.trials}
            assert by_x[0].constraints == (big + 1, 0) and by_x[0].violation == 1
            assert not by_x[1].feasible and by_x[1].feedback > 0
    for invalid in ("12", [True, 1], [1, "0"], {1: 2, 2: 3}):
        s = Study({"x": [1]}, **opts)
        assert s.run(lambda p: Measurement(0, 1, invalid)).n_failures == 1
        assert s.trials[0].cost == 1
    with pytest.raises(ValueError):
        Study({"x": [0]}, limits="12")


def test_internal_child_rejections_are_free_and_replayable(tmp_path):
    opts = dict(
        method="discrete_ga",
        population_size=2,
        seed=5,
        max_evals=4,
        crossover=False,
        mutation=0,
    )
    for _ in range(2):
        with Journal(tmp_path / "reject", versions=VERSIONS, cost_bound=1) as j:
            s = Study({"x": range(6)}, journal=j, **opts)
            assert s.run(lambda p: Measurement(1, 1)).n_evals == j.budget.confirmed == 4
            assert s.rejected_children == 16
            assert [t.source for t in s.trials[2:]] == ["fallback", "fallback"]
