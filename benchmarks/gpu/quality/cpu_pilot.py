"""Pick BLAS parallelism on validation-only pilot seeds."""

import json
import random
from statistics import median
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from ..population import optimize
from . import workload as w


def compare(data):
    times = {n: [] for n in (1, 2, 4, 8)}
    for seed in w.PILOT[:5]:
        order = list(times)
        random.Random(seed).shuffle(order)
        for threads in order:
            with threadpool_limits(limits=threads, user_api="blas"):
                start = perf_counter_ns()
                arrays = w.inputs(data)
                scratch = np.empty((w.POP, len(data[1])))
                result = optimize(
                    (w.POP, w.DIM),
                    w.BUDGET,
                    seed,
                    lambda x: w.cpu_loss(x, *arrays, scratch),
                )
                elapsed = (perf_counter_ns() - start) / 1e6
                assert w.check(result.position, data)["loss"] == result.score
                times[threads].append(elapsed)
    return dict(times=times, best=min(times, key=lambda n: median(times[n])))


if __name__ == "__main__":
    print(json.dumps({k: compare(w.load(w.CACHE, k)) for k in w.SIZES}, indent=2))
