"""Bounded local executors. The parent owns the optimizer and commits replies."""

import asyncio
import math
import multiprocessing as mp
import pickle
from multiprocessing.connection import wait
from time import perf_counter


def validate(objective, n_workers, timeout):
    if not callable(objective):
        raise TypeError("objective must be callable")
    if type(n_workers) is not int or n_workers < 1:
        raise ValueError("n_workers must be a positive integer")
    if timeout is not None and (
        isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0
    ):
        raise ValueError("timeout must be positive and finite")


def _worker(pipe, objective):
    import numexpr
    from threadpoolctl import threadpool_limits

    numexpr.set_num_threads(1)
    with pipe, threadpool_limits(limits=1):
        while True:
            try:
                payload = pipe.recv()
            except EOFError:
                return
            start = perf_counter()
            pipe.send(start)
            try:
                value = objective(payload)
                pipe.send(("completed", value, None, perf_counter() - start))
            except Exception as exc:  # noqa: BLE001 - isolate user objective failures
                pipe.send(("failed", None, type(exc).__name__, perf_counter() - start))


def _spawn(objective):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=_worker, args=(child, objective))
    try:
        process.start()
    except Exception:
        parent.close()
        raise
    finally:
        child.close()
    return parent, process


def _stop(pipe, process, *, force=False):
    pipe.close()
    if force and process.is_alive():
        process.terminate()
    process.join(timeout=1)
    if process.is_alive():
        process.kill()
        process.join()
    process.close()


def _interrupted(study, trial_id, reply=None):
    """Preserve available replies while unwinding another task's error."""
    if reply is not None:
        value, status, error, start, duration = reply
        try:
            study.tell(
                trial_id,
                value,
                status=status,
                error=error,
                started_at=start,
                duration=duration,
            )
            return
        except (ValueError, TypeError, OverflowError):
            # Invalid values or missing charges still need reconciliation.
            pass
    study.tell(trial_id, status="unknown" if study.journal is not None else "cancelled")


def run_processes(study, objective, n_workers, timeout, pass_trial):
    # A separate pipe per worker lets us retire a timed-out process without
    # corrupting the other workers' queues or waiting for the stuck call.
    from importlib.util import find_spec

    if find_spec("threadpoolctl") is None:
        raise ImportError("Process execution requires hyponic[parallel]")
    try:
        pickle.dumps(objective)
    except (TypeError, AttributeError, pickle.PicklingError) as exc:
        raise TypeError("spawn requires a picklable module-level objective") from exc

    workers, active, deadlines, starts = {}, {}, {}, {}
    try:
        while not study.done:
            while len(active) < n_workers:
                batch = study.ask(1)
                if not batch:
                    break
                trial = batch[0]
                pipe = next((p for p in workers if p not in active), None)
                if pipe is None:
                    try:
                        pipe, workers_process = _spawn(objective)
                    except BaseException:
                        study.tell(
                            trial.id, status="cancelled", error="startup", cost=0
                        )
                        raise
                    workers[pipe] = workers_process
                active[pipe] = trial
                try:
                    pipe.send(trial if pass_trial else trial.params)
                except (TypeError, AttributeError, pickle.PicklingError) as exc:
                    study.tell(trial.id, status="failed", error="serialization", cost=0)
                    raise TypeError("spawn requires picklable parameters") from exc
                deadlines[pipe] = perf_counter() + 60  # separate startup allowance
            if not active:
                if study.done:
                    break
                raise RuntimeError(
                    "Waiting for pending trials. Reconcile unresolved IDs"
                )
            delay = (
                max(0, min(deadlines.values()) - perf_counter()) if deadlines else None
            )
            ready = wait(active, timeout=delay)
            for pipe in list(active):
                if pipe in ready:
                    try:
                        message = pipe.recv()
                    except (EOFError, OSError):
                        status, value, error, duration = (
                            "failed",
                            None,
                            "WorkerExit",
                            None,
                        )
                    else:
                        if isinstance(message, float):
                            starts[pipe] = message
                            if timeout is None:
                                deadlines.pop(pipe)
                            else:
                                deadlines[pipe] = message + timeout
                            continue
                        status, value, error, duration = message
                        if timeout is not None and duration > timeout:
                            status, value, error = "timeout", None, "TimeoutError"
                elif pipe in deadlines and perf_counter() >= deadlines[pipe]:
                    status, value, error = "timeout", None, "TimeoutError"
                    duration = perf_counter() - starts[pipe] if pipe in starts else None
                else:
                    continue
                if status == "timeout" or error == "WorkerExit":
                    _stop(pipe, workers.pop(pipe), force=True)
                deadlines.pop(pipe, None)
                trial = active[pipe]
                study.tell(
                    trial.id,
                    value,
                    status=status,
                    error=error,
                    started_at=starts.pop(pipe, None),
                    duration=duration,
                )
                del active[pipe]
    finally:
        for pipe, process in workers.items():
            _stop(pipe, process, force=pipe in active)
        for trial in active.values():
            _interrupted(study, trial.id)
    return study.result


async def run_async(study, objective, n_workers, timeout, pass_trial):
    validate(objective, n_workers, timeout)
    replies = asyncio.Queue(maxsize=n_workers)
    active = {}

    async def evaluate(trial):
        start = perf_counter()
        try:
            request = objective(trial if pass_trial else trial.params)
            value = await asyncio.wait_for(request, timeout)
            status, error = "completed", None
        except asyncio.TimeoutError:  # noqa: UP041 - distinct on Python 3.10
            status, value, error = "timeout", None, "TimeoutError"
        except asyncio.CancelledError:
            status, value, error = "cancelled", None, "CancelledError"
        except Exception as exc:  # noqa: BLE001 - isolate user objective failures
            status, value, error = "failed", None, type(exc).__name__
        return value, status, error, start, perf_counter() - start

    try:
        while not study.done:
            while len(active) < n_workers:
                batch = study.ask()
                if not batch:
                    break
                trial = batch[0]
                coroutine = evaluate(trial)
                try:
                    task = asyncio.create_task(coroutine)
                except BaseException:
                    coroutine.close()
                    study.tell(trial.id, status="cancelled", error="startup", cost=0)
                    raise
                active[task] = trial.id
                task.add_done_callback(replies.put_nowait)
            if not active:
                if study.done:
                    break
                raise RuntimeError(
                    "Waiting for pending trials. Reconcile unresolved IDs"
                )
            task = await replies.get()
            value, status, error, start, elapsed = task.result()
            study.tell(
                active[task],
                value,
                status=status,
                error=error,
                started_at=start,
                duration=elapsed,
            )
            del active[task]
    finally:
        for task in active:
            task.cancel()
        remaining = await asyncio.gather(*active, return_exceptions=True)
        for trial_id, reply in zip(active.values(), remaining):
            if isinstance(reply, asyncio.CancelledError):
                # Cancelled before evaluate() started.
                study.tell(trial_id, status="cancelled", cost=0)
            else:
                _interrupted(
                    study, trial_id, reply if isinstance(reply, tuple) else None
                )
    return study.result
