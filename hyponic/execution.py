"""Bounded local executors. The parent owns the optimizer and commits replies."""

import asyncio
import math
import multiprocessing as mp
import pickle
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from multiprocessing.reduction import ForkingPickler
from threading import Event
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
        pipe.send(None)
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


_STARTUP_TIMEOUT = 60.0


class _ProcessSlot:
    """One reusable process. Its supervisor never touches the study or SQLite."""

    def __init__(self, stopping):
        self.stopping = stopping
        self.pipe = None
        self.dispatched = False

    def close(self, *, force=False):
        if self.pipe is not None:
            _stop(self.pipe, self.process, force=force)
            self.pipe = None

    def _receive(self, deadline):
        while True:
            # Periodically observe pool shutdown even for calls without a deadline.
            remaining = 0.1 if deadline is None else deadline - perf_counter()
            if self.pipe.poll(min(0.1, max(0, remaining))):
                return self.pipe.recv()
            if self.stopping.is_set():
                raise InterruptedError
            if remaining <= 0:
                raise TimeoutError

    def evaluate(self, objective, payload, timeout):
        start = None
        deadline = perf_counter() + _STARTUP_TIMEOUT
        new = self.pipe is None
        if new:
            self.pipe, self.process = _spawn(objective)
        try:
            if new:
                self._receive(deadline)  # Worker initialized and ready to read.
            try:
                data = ForkingPickler.dumps(payload)
            except (TypeError, AttributeError, pickle.PicklingError) as exc:
                raise TypeError("spawn requires picklable parameters") from exc
            if self.stopping.is_set():
                raise InterruptedError
            if perf_counter() >= deadline:
                raise TimeoutError
            self.dispatched = True
            self.pipe.send_bytes(data)
            start = self._receive(deadline)
            end = None if timeout is None else start + timeout
            status, value, error, elapsed = self._receive(end)
            if timeout is None or elapsed <= timeout:
                return value, status, error, start, elapsed
        except TimeoutError:
            pass
        except (EOFError, OSError):
            self.close(force=True)
            return None, "failed", "WorkerExit", start, None
        self.close(force=True)
        elapsed = None if start is None else perf_counter() - start
        return None, "timeout", "TimeoutError", start, elapsed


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

    # Each pipe has its own supervisor so starting a process or sending a
    # large payload cannot delay another worker's deadline.
    stopping = Event()
    pool = ThreadPoolExecutor(max_workers=n_workers)
    active, idle, slots = {}, [], []
    try:
        while not study.done:
            while len(active) < n_workers:
                batch = study.ask()
                if not batch:
                    break
                trial = batch[0]
                if idle:
                    slot = idle.pop()
                else:
                    slot = _ProcessSlot(stopping)
                    slots.append(slot)
                slot.dispatched = False
                try:
                    future = pool.submit(
                        slot.evaluate,
                        objective,
                        trial if pass_trial else trial.params,
                        timeout,
                    )
                except BaseException:
                    study.tell(trial.id, status="cancelled", error="startup", cost=0)
                    raise
                active[future] = slot, trial.id
            if not active:
                if study.done:
                    break
                raise RuntimeError(
                    "Waiting for pending trials. Reconcile unresolved IDs"
                )
            ready, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in ready:
                slot, trial_id = active[future]
                value, status, error, start, duration = future.result()
                study.tell(
                    trial_id,
                    value,
                    status=status,
                    error=error,
                    started_at=start,
                    duration=duration,
                    cost=None if slot.dispatched else 0,
                    evaluated=slot.dispatched,
                )
                del active[future]
                idle.append(slot)
    finally:
        stopping.set()
        pool.shutdown(wait=True, cancel_futures=True)
        for slot in slots:
            slot.close(force=bool(active))
        for future, (slot, trial_id) in active.items():
            if not slot.dispatched:
                study.tell(trial_id, status="cancelled", error="startup", cost=0)
            else:
                reply = None if future.exception() else future.result()
                _interrupted(study, trial_id, reply)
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
