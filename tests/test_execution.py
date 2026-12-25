import asyncio
import time
from functools import partial
from pathlib import Path

import pytest

import hyponic as hp

pytestmark = pytest.mark.integration

SPACE = {"x": (-2, 2)}


def cpu_trial(trial):
    # A rendezvous makes the overlap check independent of process startup skew.
    if trial.id < 4 and trial.params.get("path"):
        path = Path(trial.params["path"])
        (path / str(trial.id)).touch()
        until = time.monotonic() + 15
        while len(list(path.iterdir())) < 4:
            if time.monotonic() > until:
                raise TimeoutError
            time.sleep(0.01)
    return trial.params["x"] ** 2 + trial.seed % 7


def slow_or_fail(trial):
    if trial.id == 0:
        time.sleep(4)
    if trial.id == 1:
        raise ValueError
    return trial.id


def limits(config, *, estimator):
    import numexpr
    from threadpoolctl import threadpool_info

    estimator.fit([[0], [1]], [0, 1])
    return max(
        [estimator.n_jobs, numexpr.get_num_threads()]
        + [p["num_threads"] for p in threadpool_info()]
    )


def peak(study):
    events = []
    for trial in study.trials:
        events.extend([(trial.started_at, 1), (trial.started_at + trial.duration, -1)])
    total = high = 0
    for _, delta in sorted(events):
        total += delta
        high = max(total, high)
    return high


@pytest.mark.slow
def test_process_order_seed_and_overlap(tmp_path):
    options = {"seed": 12, "max_evals": 11, "population_size": 5}
    space = {**SPACE, "path": [str(tmp_path)]}
    many = hp.Study(space, **options)
    result = many.run(cpu_trial, backend="process", n_workers=4, pass_trial=True)
    assert peak(many) == 4 and result.n_failures == 0
    one = hp.Study(space, **options)
    assert result == one.run(cpu_trial, backend="process", n_workers=1, pass_trial=True)
    assert result == hp.minimize(cpu_trial, space, pass_trial=True, **options)
    assert [(t.params, t.seed, t.value) for t in one.trials] == [
        (t.params, t.seed, t.value) for t in many.trials
    ]


@pytest.mark.slow
def test_process_replaces_timed_out_worker():
    study = hp.Study(SPACE, max_evals=5, seed=3)
    result = study.run(
        slow_or_fail, backend="process", n_workers=1, timeout=0.25, pass_trial=True
    )
    assert [t.status for t in study.trials[:2]] == ["timeout", "failed"]
    assert result.best_value == 2 and result.n_failures == 2
    assert study.trials[0].duration < 3


@pytest.mark.slow
def test_process_limits_and_serialization():
    from sklearn.ensemble import RandomForestRegressor

    objective = partial(
        limits, estimator=RandomForestRegressor(n_estimators=2, n_jobs=1)
    )
    assert hp.minimize(objective, SPACE, backend="process", max_evals=1).best_value == 1
    with pytest.raises(TypeError, match="picklable"):
        hp.minimize(lambda x: x, SPACE, backend="process")


@pytest.mark.slow
def test_async_overlap_and_order():
    async def request(trial):
        await asyncio.sleep(0.003 * (5 - trial.id % 5))
        return cpu_trial(trial)

    options = {"max_evals": 17, "population_size": 6, "seed": 14}
    study = hp.Study(SPACE, **options)
    result = asyncio.run(study.run_async(request, n_workers=4, pass_trial=True))
    assert peak(study) == 4
    assert result == hp.minimize(cpu_trial, SPACE, pass_trial=True, **options)
    assert result == asyncio.run(
        hp.minimize_async(request, SPACE, n_workers=1, pass_trial=True, **options)
    )


@pytest.mark.slow
def test_async_errors_and_timeout_do_not_block_generation():
    async def request(trial):
        if trial.id == 0:
            await asyncio.sleep(10)
        if trial.id == 1:
            raise OSError
        return trial.id

    study = hp.Study(SPACE, max_evals=11, seed=1)
    result = asyncio.run(
        study.run_async(request, n_workers=2, timeout=0.05, pass_trial=True)
    )
    assert result.n_evals == 11 and result.n_failures == 2
    assert [t.status for t in study.trials[:2]] == ["timeout", "failed"]
    assert peak(study) <= 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_workers": 0},
        {"n_workers": True},
        {"timeout": -1},
        {"timeout": 1},
        {"backend": "threads"},
    ],
)
def test_bad_backend_settings(kwargs):
    with pytest.raises(ValueError):
        hp.minimize(cpu_trial, SPACE, **kwargs)


class SlowSetup:
    """Simulate model initialization during child process startup."""

    def __init__(self, path):
        self.path = path

    def __setstate__(self, state):
        import time

        time.sleep(1.5)
        self.__dict__.update(state)

    def __call__(self, trial):
        import time

        if trial.id == 0:
            time.sleep(0.9)
            self.path.touch()
        return trial.id


@pytest.mark.slow
def test_large_payload_does_not_disable_another_workers_timeout(tmp_path):
    late = tmp_path / "past_deadline"
    study = hp.Study({"blob": [b"x" * (2**21)]}, max_evals=2, seed=5)
    result = study.run(
        SlowSetup(late), backend="process", n_workers=2, timeout=0.15, pass_trial=True
    )
    first, second = study.trials
    assert (first.status, second.status) == ("timeout", "completed")
    assert result.best_value == 1
    assert not late.exists(), (first.duration, second.started_at - first.started_at)


@pytest.mark.slow
def test_startup_timeout_is_not_billed(tmp_path, monkeypatch):
    import hyponic.execution as execution

    monkeypatch.setattr(execution, "_STARTUP_TIMEOUT", 0.1)
    versions = {"model": "a", "data": "b", "evaluator": "c"}
    with hp.Journal(tmp_path / "cost.db", versions=versions, cost_bound=1) as log:
        study = hp.Study(SPACE, max_evals=1, journal=log)
        with pytest.raises(ValueError, match="No finite"):
            study.run(
                SlowSetup(tmp_path / "marker"), backend="process", pass_trial=True
            )
        assert not log.budget.reserved and not study.unresolved
        assert study.trials[0].status == "timeout"
        assert not (tmp_path / "marker").exists()


class ExitAtStartup:
    def __init__(self):
        self.data = 1

    def __setstate__(self, state):
        raise SystemExit(1)

    def __call__(self, params):
        return 1


@pytest.mark.slow
def test_exit_during_startup_releases_reservation(tmp_path):
    versions = {"model": "a", "data": "b", "evaluator": "c"}
    with hp.Journal(tmp_path / "exit", versions=versions, cost_bound=1) as log:
        study = hp.Study(SPACE, max_evals=1, journal=log)
        with pytest.raises(ValueError, match="No finite"):
            study.run(ExitAtStartup(), backend="process")
        assert not log.budget.reserved and not study.unresolved
        assert study.trials[0].error == "WorkerExit"
        assert study.trials[0].cost == 0
