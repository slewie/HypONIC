import asyncio
import sqlite3

import pytest

import hyponic as hp

pytestmark = pytest.mark.integration

BACKENDS = ["serial", "async", pytest.param("process", marks=pytest.mark.slow)]
VERSIONS = {"data": "1", "model": "tree", "evaluator": "rmse"}
SPACE = {"x": (-3, 3), "category": ["a", "b"]}


def measure(trial):
    return hp.Measurement(trial.params["x"] ** 2 + trial.seed % 7, trial.id % 3 + 1)


def journal(path, **kwargs):
    return hp.Journal(path, versions=VERSIONS, **kwargs)


@pytest.mark.slow
@pytest.mark.parametrize("method", ["ga", "iwpso", "pso", "random"])
def test_crash_replay_100_ids(tmp_path, method):
    path = tmp_path / "study.db"
    opts = {"max_evals": 100, "population_size": 9, "seed": 11, "method": method}
    expected = hp.Study(SPACE, **opts)
    expected.run(measure, pass_trial=True)
    remote = {}
    crashes = 0

    while True:
        with journal(path, max_cost=300, cost_bound=3) as log:
            study = hp.Study(SPACE, journal=log, **opts)
            if study.unresolved:
                assert not study.ask(1)
                assert study.reconcile(lambda trial: None)
                assert not study.reconcile(lambda trial: remote[trial.id])
            assert log.budget.confirmed == sum(r.cost for r in remote.values())
            assert log.budget.reserved == 0
            if study.done:
                break
            batch = study.ask(9)
            assert log.budget.reserved == 3 * len(batch)
            for trial in reversed(batch):
                assert trial.id not in remote
                remote[trial.id] = measure(trial)
                if trial.id % 4:
                    assert study.tell(trial.id, remote[trial.id])
                    assert not study.tell(trial.id, -100, cost=99)
            crashes += 1
            assert crashes <= 12

    assert len(remote) == len(study.trials) == 100
    assert all(t.status == "completed" for t in study.trials)
    assert log.budget.confirmed == 199
    assert study.result == expected.result
    assert [(t.params, t.seed, t.value) for t in study.trials] == [
        (t.params, t.seed, t.value) for t in expected.trials
    ]


def test_single_writer_and_no_implicit_retry(tmp_path):
    path = tmp_path / "runs.db"
    with journal(path, cost_bound=7, max_cost=10) as log:
        study = hp.Study(SPACE, journal=log, max_evals=2)
        (trial,) = study.ask(2)
        assert log.budget.reserved == 7
        with pytest.raises(sqlite3.OperationalError, match="locked"), journal(path):
            pytest.fail("Second writer")
    with journal(path, cost_bound=7, max_cost=10) as log:
        resumed = hp.Study(SPACE, journal=log, max_evals=2)
        assert resumed.unresolved[0].seed == trial.seed
        assert resumed.unresolved[0].params == trial.params
        with pytest.raises(RuntimeError, match="Reconcile"):
            resumed.run(lambda _: pytest.fail("Double billing"))
        assert resumed.tell(trial.id, 9, cost=3)
        (other,) = resumed.ask()
        assert log.budget == hp.Budget(3, 7, 10, False, False)
        resumed.tell(other.id, 1, cost=5)
        assert log.budget.confirmed == 8
        assert log.budget.reserved == 0


@pytest.mark.parametrize("method", ["random", "pso", "iwpso", "ga"])
def test_hard_limit_partial_batch_and_restore(tmp_path, method):
    path = tmp_path / "hard.db"
    for _ in range(2):
        with journal(path, cost_bound=3, max_cost=17) as log:
            study = hp.Study(
                SPACE, journal=log, method=method, seed=3, population_size=3
            )
            result = study.run(lambda p: hp.Measurement(p["x"], 3))
            assert result.n_evals == 5
            assert log.budget == hp.Budget(15, 0, 17, False, False)
            assert result.best_value == min(t.value for t in study.trials)


def test_soft_limit_and_unknown_cost(tmp_path):
    with journal(tmp_path / "soft.db", max_cost=4) as log:
        study = hp.Study(SPACE, journal=log)
        trial = study.ask()[0]
        study.tell(trial.id, status="timeout")
        assert study.unresolved[0].status == "unknown"
        assert not study.ask()
        study.tell(trial.id, 1, cost=5)
        assert not study.ask() and study.done
        assert log.budget.confirmed == 5 and log.budget.soft and log.budget.overrun


def test_versioned_cache_explicit_repeat_and_noisy_measurements(tmp_path):
    path = tmp_path / "cache.db"
    constant = {"v": [(1, "two")]}
    with journal(path, deterministic=True) as log:
        study = hp.Study(constant, journal=log, max_evals=5)
        (first,) = study.ask(5)
        study.tell(first.id, 12, cost=1)
        (second,) = study.ask(repeat=True)
        study.tell(second.id, 7, cost=1)
        assert second.repeat
        assert not study.ask()
        assert [t.status for t in study.trials] == ["completed"] * 2 + ["cached"] * 3
        assert log.budget.confirmed == study.result.n_evals == 2

    with journal(path, deterministic=True, run_id="same") as log:
        study = hp.Study(constant, journal=log, max_evals=2)
        result = study.run(lambda _: pytest.fail("cache miss"))
        assert result.n_evals == log.budget.confirmed == 0
        assert result.best_value == 12

    with journal(path, run_id="noisy") as log:
        result = hp.minimize(lambda _: 4, constant, journal=log, max_evals=5)
        assert result.n_evals == 5

    for key in ("evaluator", "data", "model", "prompt"):
        changed = VERSIONS | {key: "new"}
        with (
            hp.Journal(path, versions=changed, deterministic=True) as log,
            pytest.raises(ValueError, match="Incompatible"),
        ):
            hp.Study(constant, journal=log, max_evals=5)
        with hp.Journal(path, versions=changed, run_id=key, deterministic=True) as log:
            study = hp.Study(constant, journal=log, max_evals=3)
            assert study.run(lambda _: 25).n_evals == 1
            assert study.result.best_value == 25


@pytest.mark.slow
def test_process_and_async_share_coordinator_accounting(tmp_path):
    async def evaluate(trial):
        await asyncio.sleep(0)
        return measure(trial)

    for backend in ("async", "process"):
        with journal(tmp_path / backend, max_cost=50, cost_bound=3) as log:
            study = hp.Study(SPACE, journal=log, max_evals=9, seed=7)
            if backend == "async":
                result = asyncio.run(
                    study.run_async(evaluate, pass_trial=True, n_workers=3)
                )
            else:
                result = study.run(
                    measure, pass_trial=True, backend="process", n_workers=2
                )
            assert result.n_evals == 9
            assert log.budget.confirmed == 18 and not log.budget.reserved


@pytest.mark.slow
def test_100_delayed_calls_resolve_uncertain_charges_once(tmp_path):
    remote = {}
    path = tmp_path / "async.db"

    async def request(trial):
        assert trial.id not in remote
        remote[trial.id] = measure(trial)
        await asyncio.sleep((trial.id % 5) * 0.001)
        if trial.id % 13 == 0:
            raise ConnectionError
        return remote[trial.id]

    async def search():
        with journal(path, cost_bound=3, max_cost=300) as log:
            study = hp.Study(SPACE, journal=log, seed=7, max_evals=100)
            while not study.done:
                try:
                    await study.run_async(request, n_workers=4, pass_trial=True)
                except RuntimeError as exc:
                    assert "Reconcile" in str(exc)
                    assert study.unresolved
                    assert not study.reconcile(lambda t: remote[t.id])
            assert len(study.trials) == len(remote) == 100
            assert all(t.status == "completed" for t in study.trials)
            assert log.budget.confirmed == 199
            assert log.budget.reserved == 0

    asyncio.run(search())


def test_overrun_blocks_new_work_and_preserves_charge(tmp_path):
    with journal(tmp_path / "limit", cost_bound=1, max_cost=10) as log:
        study = hp.Study(SPACE, journal=log)
        trial = study.ask()[0]
        with pytest.raises(ValueError):
            study.tell(trial.id, 9, cost=-2)
        assert log.budget.reserved == 1
        study.tell(trial.id, 1, cost=2)
        assert not study.ask() and log.budget.overrun
        assert log.budget.confirmed == 2


def test_cancelled_async_run_preserves_reservations(tmp_path):
    async def interrupt():
        entered = asyncio.Event()

        async def wait(_):
            entered.set()
            await asyncio.sleep(10)

        with journal(tmp_path / "cancel", cost_bound=4, max_cost=8) as log:
            study = hp.Study(SPACE, journal=log, max_evals=3)
            task = asyncio.create_task(study.run_async(wait, n_workers=2))
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(study.unresolved) == 2
            assert log.budget.reserved == 8
            for trial in study.unresolved:
                study.tell(trial.id, status="cancelled", cost=0)
            assert log.budget.reserved == 0
            assert study.run(lambda _: hp.Measurement(5, 1)).best_value == 5

    asyncio.run(interrupt())


def exit_worker(trial):
    raise SystemExit(1)


@pytest.mark.slow
def test_lost_process_needs_reconciliation(tmp_path):
    with journal(tmp_path / "exit", cost_bound=3, max_cost=3) as log:
        study = hp.Study(SPACE, journal=log, max_evals=1)
        with pytest.raises(RuntimeError, match="Reconcile"):
            study.run(exit_worker, backend="process", pass_trial=True)
        assert log.budget.reserved == 3
        assert study.unresolved[0].error == "WorkerExit"
        study.reconcile(lambda _: hp.Measurement(7, 2))
        assert study.result.best_value == 7
        assert log.budget.confirmed == 2 and not log.budget.reserved


def test_invalid_config_does_not_claim_run_id(tmp_path):
    path = tmp_path / "settings"
    with journal(path) as log, pytest.raises(ValueError, match="population_size"):
        hp.Study(SPACE, population_size=0, journal=log)
    with journal(path) as log:
        assert hp.minimize(lambda _: 1, SPACE, max_evals=1, journal=log).best_value == 1


def test_later_cache_fill_cannot_change_finished_run(tmp_path):
    opts = dict(deterministic=True, max_cost=1, cost_bound=1)
    results = []
    calls = []

    def score(p):
        calls.append(p["x"])
        return hp.Measurement(1 - p["x"], 1)

    for name in ("A", "B", "A"):
        with journal(tmp_path / "db", run_id=name, **opts) as log:
            study = hp.Study(
                {"x": [0, 1]}, method="random", seed=0, max_evals=2, journal=log
            )
            was_done = study.done
            results.append(study.run(score))
    assert len(calls) == 2
    assert (was_done, results[-1]) == (True, results[0])


def test_stop_after_explicit_repeat_is_durable(tmp_path):
    opts = dict(deterministic=True, max_cost=1, cost_bound=1)
    with journal(tmp_path / "db", **opts) as log:
        study = hp.Study({"x": [0]}, seed=8, max_evals=3, journal=log)
        study.tell(study.ask()[0].id, hp.Measurement(5, 1))
        assert not study.ask(repeat=True) and study.done
        result = study.result
    with journal(tmp_path / "db", **opts) as log:
        restored = hp.Study({"x": [0]}, seed=8, max_evals=3, journal=log)
        assert restored.done and restored.result == result
        assert len(restored.trials) == 1


def test_interrupted_before_cost_stop(tmp_path):
    path = tmp_path / "before-stop"
    with journal(path, max_cost=1, cost_bound=1) as log:
        study = hp.Study(SPACE, seed=2, journal=log)
        study.tell(study.ask()[0].id, 6, cost=1)
        assert not study.done
    for _ in range(2):
        with journal(path, max_cost=1, cost_bound=1) as log:
            study = hp.Study(SPACE, seed=2, journal=log)
            assert not study.ask() and study.done
            assert study.result.best_value == 6 and len(study.trials) == 1
            assert log.budget.confirmed == 1


def test_failed_reservation_does_not_shift_trial_seed(tmp_path):
    path = tmp_path / "db"
    with journal(path) as log:
        study = hp.Study(SPACE, seed=7, max_evals=1, journal=log)
        log.db.execute("""CREATE TEMP TRIGGER fail_once BEFORE INSERT ON trials
                          BEGIN SELECT RAISE(ABORT, 'no write'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="no write"):
            study.ask()
        assert not study.trials
        log.db.execute("DROP TRIGGER fail_once")
        original = study.run(lambda p: 2)
    with journal(path) as log:
        restored = hp.Study(SPACE, seed=7, max_evals=1, journal=log)
        assert restored.result == original


def test_failed_multitrial_ask_keeps_ids_recoverable(tmp_path):
    with journal(tmp_path / "db", cost_bound=2, max_cost=6) as log:
        study = hp.Study(SPACE, seed=7, max_evals=3, journal=log)
        log.db.execute("""CREATE TEMP TRIGGER fail_second BEFORE INSERT ON trials
                          WHEN NEW.id=1 BEGIN SELECT RAISE(ABORT, 'no write'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="no write"):
            study.ask(3)
        assert not study.trials and log.budget.reserved == 0
        log.db.execute("DROP TRIGGER fail_second")
        with journal(tmp_path / "control", cost_bound=2, max_cost=6) as control:
            expected = hp.Study(SPACE, seed=7, max_evals=3, journal=control)
            assert study.ask(3) == expected.ask(3)
        assert log.budget.reserved == 6


def test_failed_issue_after_cached_generation(tmp_path):
    path = tmp_path / "cache.db"
    opts = dict(seed=7, max_evals=4, population_size=1, method="random")
    with journal(path, deterministic=True, run_id="warm") as log:
        hp.minimize(
            lambda _: 4, SPACE, seed=7, max_evals=1, method="random", journal=log
        )
    with journal(path, deterministic=True) as log:
        study = hp.Study(SPACE, **opts, journal=log)
        log.db.execute("""CREATE TEMP TRIGGER fail_next BEFORE INSERT ON trials
                          WHEN NEW.id=1 BEGIN SELECT RAISE(ABORT, 'no write'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="no write"):
            study.ask()
        assert not study.trials and not study.done
        log.db.execute("DROP TRIGGER fail_next")
        study.run(lambda _: 4)
        assert study.trials[0].status == "cached"
        assert study.result.n_evals == 3
    with journal(path, deterministic=True) as log:
        assert hp.Study(SPACE, **opts, journal=log).trials == study.trials


def test_failed_ask_preserves_existing_pending(tmp_path):
    with journal(tmp_path / "db", cost_bound=1) as log:
        study = hp.Study(SPACE, seed=7, max_evals=3, journal=log)
        first = study.ask()[0]
        log.db.execute("""CREATE TEMP TRIGGER fail_last BEFORE INSERT ON trials
                          WHEN NEW.id=2 BEGIN SELECT RAISE(ABORT, 'no write'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="no write"):
            study.ask(2)
        assert study.trials == (first,) and log.budget.reserved == 1
        assert study.tell(first.id, 9, cost=1)
        log.db.execute("DROP TRIGGER fail_last")
        assert study.run(lambda _: hp.Measurement(5, 1)).best_value == 5
        assert log.budget.confirmed == 3 and not log.budget.reserved


def missing_cost(trial):
    return 3


async def missing_cost_async(trial):
    return missing_cost(trial)


@pytest.mark.parametrize("backend", BACKENDS)
def test_failed_reply_validation_leaves_no_orphan(backend, tmp_path):
    with journal(tmp_path / "db", cost_bound=3, max_cost=6) as log:
        study = hp.Study(SPACE, seed=7, max_evals=3, journal=log)
        with pytest.raises(ValueError, match="cost"):
            if backend == "async":
                asyncio.run(study.run_async(missing_cost_async, n_workers=2))
            else:
                study.run(missing_cost, backend=backend, n_workers=2)
        assert not any(t.status == "pending" for t in study.trials), [
            (t.id, t.status, t.reserved) for t in study.trials
        ]
        # A second process may still be starting when the first reply fails.
        # Only dispatched requests require reconciliation.
        pending = study.unresolved
        assert 1 <= len(pending) <= 2
        assert log.budget.reserved == 3 * len(pending)
        unsent = [t for t in study.trials if t not in pending]
        assert all(t.cost == 0 and not t.evaluated for t in unsent)
        study.reconcile(lambda t: hp.Measurement(3, 1))
        assert not log.budget.reserved and log.budget.confirmed == len(pending)
        result = study.run(lambda _: hp.Measurement(4, 1))
        assert result.best_value == 3 and len(study.trials) == 3
        assert study.trials[-1].value == 4
        assert result.n_evals == log.budget.confirmed == 3 - len(unsent)


def test_spawn_failure_cannot_reserve_an_unsent_request(tmp_path, monkeypatch):
    import hyponic.execution as execution

    def fail(_):
        raise OSError("no capacity")

    monkeypatch.setattr(execution, "_spawn", fail)
    with journal(tmp_path / "db", cost_bound=1, max_cost=1) as log:
        study = hp.Study(SPACE, seed=7, max_evals=1, journal=log)
        with pytest.raises(OSError, match="no capacity"):
            study.run(missing_cost, backend="process")
        assert not log.budget.reserved and not study.unresolved


def test_async_error_preserves_other_completed_measurements(tmp_path):
    async def objective(trial):
        return 2 if trial.id == 0 else hp.Measurement(4, 2)

    with journal(tmp_path / "async", cost_bound=3) as log:
        study = hp.Study(SPACE, max_evals=2, journal=log)
        with pytest.raises(ValueError, match="cost"):
            asyncio.run(study.run_async(objective, n_workers=2, pass_trial=True))
        assert [t.status for t in study.trials] == ["unknown", "completed"]
        assert log.budget.confirmed == 2 and log.budget.reserved == 3
        study.reconcile(lambda _: hp.Measurement(2, 1))
        assert log.budget.confirmed == 3 and study.result.best_value == 2


def connection_loss(trial):
    if trial.id == 0:
        raise ConnectionError
    return hp.Measurement(2, 5)


async def connection_loss_async(trial):
    return connection_loss(trial)


@pytest.mark.parametrize("backend", BACKENDS)
def test_reconcile_without_cost_limit(tmp_path, backend):
    path = tmp_path / "charges"
    opts = dict(max_evals=2, seed=2)
    with journal(path) as log:
        study = hp.Study(SPACE, **opts, journal=log)
        if backend == "serial":
            with pytest.raises(ConnectionError):
                study.run(connection_loss, pass_trial=True)
        else:
            with pytest.raises(RuntimeError, match="Reconcile"):
                if backend == "async":
                    asyncio.run(
                        study.run_async(
                            connection_loss_async, n_workers=2, pass_trial=True
                        )
                    )
                else:
                    study.run(
                        connection_loss, backend="process", n_workers=2, pass_trial=True
                    )
        assert [t.id for t in study.unresolved] == [0]
        assert not study.ask()
        assert not study.reconcile(lambda _: hp.Measurement(1, 5))
        assert not study.tell(0, 0, cost=99)
        result = study.run(connection_loss, pass_trial=True)
        assert (log.budget.confirmed, result.best_value) == (10, 1)
    with journal(path) as log:
        restored = hp.Study(SPACE, **opts, journal=log)
        assert restored.result == result and log.budget.confirmed == 10


def test_confirmed_free_failure_without_limit(tmp_path):
    with journal(tmp_path / "free") as log:
        study = hp.Study(SPACE, max_evals=2, journal=log)
        first, second = study.ask(2)
        study.tell(first.id, status="failed", cost=0)
        study.tell(second.id, 4)
        assert not study.unresolved and study.result.n_failures == 1
        assert log.budget.confirmed == 0


def test_evaluation_counts_survive_resume_and_cache(tmp_path):
    opts = dict(max_evals=4, seed=8)
    for replay in (False, True):
        with journal(tmp_path / "count", deterministic=True) as log:
            study = hp.Study({"v": [0]}, journal=log, **opts)
            if not replay:
                a, b = study.ask(2, repeat=True)
                study.tell(a.id, status="cancelled", cost=0)
                study.tell(b.id, status="cancelled", cost=0, evaluated=True)
                study.run(lambda _: 4)
            assert [t.evaluated for t in study.trials] == [False, True, True, False]
            assert study.result.n_evals == 2 and study.result.n_failures == 1
