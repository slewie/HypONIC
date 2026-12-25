"""Measure completed searches including process startup and shutdown."""

import asyncio
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

import hyponic as hp

SPACE = {"x": (-2, 2), "y": (-2, 2)}
OPTIONS = {"seed": 42, "population_size": 16, "max_evals": 32}


def loss(params):
    return params["x"] ** 2 + params["y"] ** 2


def cpu(params):
    # Fixed local numerical workload. The evaluated loss is identical for I/O.
    matrix = np.random.default_rng(42).standard_normal((384, 384))
    for _ in range(32):
        matrix @ matrix
    return loss(params)


async def io(params):
    await asyncio.sleep(0.05)
    return loss(params)


def peak(trials):
    events = []
    for trial in trials:
        events.extend([(trial.started_at, 1), (trial.started_at + trial.duration, -1)])
    active = maximum = 0
    for _, delta in sorted(events):
        active += delta
        maximum = max(maximum, active)
    return maximum


def measure():
    print("| Backend | Workers | Peak active calls | Wall time (s) |")
    print("|---|---:|---:|---:|")
    reference = None
    for backend in ("serial", "process", "asyncio"):
        for workers in (1,) if backend == "serial" else (1, 2, 4, 8):
            start = perf_counter()
            study = hp.Study(SPACE, **OPTIONS)
            if backend == "asyncio":
                result = asyncio.run(study.run_async(io, n_workers=workers))
            else:
                result = study.run(cpu, backend=backend, n_workers=workers)
            elapsed = perf_counter() - start
            assert result.n_evals == 32 and result.n_failures == 0
            trace = [(t.id, t.params, t.value) for t in study.trials]
            if reference is None:
                reference = trace
            assert trace == reference
            concurrency = peak(study.trials)
            assert concurrency <= workers
            print(
                f"| {backend} | {workers} | {concurrency} | {elapsed:.3f} |", flush=True
            )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        measure()
