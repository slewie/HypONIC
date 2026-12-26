"""Time complete searches, synchronized checkpoints and stage profiles separately."""

import argparse
import tracemalloc
from collections import defaultdict
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .population import motion, optimize, records, sphere
from .protocol import GENERATIONS, MEMORY_LIMIT, SEEDS, SIZES, TARGETS

BACKENDS = ("numpy", "eager", "compiled")
CASES = [("sphere", size) for size in SIZES] + [("ensemble", (256, 64))]


def predictions():
    """64 biased regressors evaluated on the same 512 synthetic examples."""
    rng = np.random.default_rng(42)
    target = rng.normal(size=512)
    bias = 0.38 + np.linspace(-1.5, 1.5, 64)[:, None]
    return target + bias + rng.normal(scale=1.3, size=(64, 512)), target


def ensemble(x, pred, target, xp):
    weights = x + 1.0
    total = weights.sum(1)[:, None]
    weights = xp.where(
        total > 0, weights / xp.where(total > 0, total, 1.0), 1.0 / x.shape[1]
    )
    residual = weights @ pred - target
    return (residual * residual).mean(1)


class Stages:
    """Instrument a separate pass. GPU intervals include any launch gaps."""

    def __init__(self, xp):
        self.xp = xp
        self.labels = []
        if xp is not np:
            self.events = [
                xp.cuda.Event(enable_timing=True) for _ in range(4 * GENERATIONS + 12)
            ]
            for event in self.events:
                event.record()
            xp.cuda.synchronize()
        else:
            self.events = []

    def mark(self, label):
        if self.xp is np:
            self.events.append(perf_counter())
        else:
            self.events[len(self.labels)].record()
        self.labels.append(label)

    def totals(self):
        times = defaultdict(float)
        for i, name in enumerate(self.labels[1:]):
            a, b = self.events[i : i + 2]
            times[name] += (b - a) * 1000 if self.xp is np else a.elapsed_time(b)
        return dict(times)


def operators(backend, objective):
    functions = (motion, records, sphere if objective == "sphere" else ensemble)
    if backend != "compiled":
        return functions
    import torch

    # Keep identical stage boundaries in the profiled and uninstrumented calls.
    return tuple(torch.compile(f, fullgraph=True, dynamic=True) for f in functions)


def run(xp, size, seed, ops, data, *, profile=None, trace=None):
    move, update, score = ops
    if profile:
        profile("start")
    if data is not None:
        pred, y = (
            data if xp is np else [xp.as_tensor(arr, device="cuda") for arr in data]
        )
        score = partial(score, pred=pred, target=y, xp=xp)
    if profile:
        profile("inputs")

    def checkpoint(used, state):
        value = state.g_best.item()
        trace.append((used, value, perf_counter()))

    return optimize(
        size,
        size[0] * (GENERATIONS + 1),
        seed,
        score,
        xp=xp,
        move=move,
        update=update,
        mark=profile,
        observe=checkpoint if trace is not None else None,
    )


def measure(backend, objective, size, data, seed, ops=None):
    """First call includes operator construction and specialization on this shape."""
    if backend == "numpy":
        xp = np
    else:
        import torch as xp

        xp.cuda.synchronize()
        xp.cuda.reset_peak_memory_stats()

    start = perf_counter()
    first = ops is None
    if first:
        ops = operators(backend, objective)

    def execute(**kwargs):
        return run(xp, size, seed, ops, data, **kwargs)

    result = execute()
    if xp is not np:
        xp.cuda.synchronize()
    total = (perf_counter() - start) * 1000
    peak = None if xp is np else xp.cuda.max_memory_allocated()
    if peak and peak > MEMORY_LIMIT:
        raise MemoryError("Tensor allocation limit exceeded")
    # Independent host verification of the returned score, outside the clock.
    x = result.position[None, :]
    check = sphere(x) if data is None else ensemble(x, *data, np)
    if result.failures or not np.isclose(
        check[0], result.score, rtol=1e-10, atol=1e-10
    ):
        raise ValueError("Invalid solution")
    row = dict(
        seed=seed,
        backend=backend,
        objective=objective,
        size=size,
        ms=total,
        score=result.score,
        evals=result.evaluations,
        first=first,
        peak_bytes=peak,
    )
    if first:
        return ops, row

    trace = []
    begin = perf_counter()
    traced = execute(trace=trace)
    row["checkpoints"] = [
        (used, value, (end - begin) * 1000) for used, value, end in trace
    ]
    row["hit_ms"] = next(
        (ms for _, score, ms in row["checkpoints"] if score <= TARGETS[objective]), None
    )
    stages = Stages(xp)
    profiled = execute(profile=stages.mark)
    if xp is not np:
        xp.cuda.synchronize()
    row["stages_ms"] = stages.totals()
    for repeat in (traced, profiled):
        if (
            not np.allclose(repeat.position, result.position, rtol=1e-10, atol=1e-10)
            or repeat.score != result.score
        ):
            raise ValueError("Divergent profile")
    if xp is np:
        tracemalloc.start()
        try:
            execute()
            row["peak_bytes"] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    return ops, row


def collect():
    results = []
    for objective, size in CASES:
        data = predictions() if objective == "ensemble" else None
        functions = {}
        for backend in BACKENDS:
            functions[backend], row = measure(backend, objective, size, data, 777)
            results.append(row)
            print(objective, size, backend, "first", round(row["ms"], 2), flush=True)
        for seed in SEEDS:
            offset = seed % len(BACKENDS)
            for backend in BACKENDS[offset:] + BACKENDS[:offset]:
                _, row = measure(
                    backend, objective, size, data, seed, functions[backend]
                )
                results.append(row)
    return results


if __name__ == "__main__":
    from .provenance import store_series

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    with threadpool_limits(limits=1):
        store_series(folder, "population", collect())
