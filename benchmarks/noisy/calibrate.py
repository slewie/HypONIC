"""Independent calibration and rough block planning, outside the decision data."""

import json
import random
from statistics import median, stdev
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from .workload import BASE, CAP, GRID, Workload


def estimate(blocks):
    gaps, contrasts, times = [], [], []
    for panels in blocks:
        first, second, check = panels
        for i in first:
            a, b = first[i], second[i]
            gaps.append(abs(a - b) / min(a, b))
            times.extend([a, b])
        # Pilot proxy for dispersion of the paired saving, in baseline units.
        top = sorted(first, key=first.get)[:2]
        revised = min(top, key=lambda i: first[i] + second[i])
        contrasts.append((check[top[0]] - check[revised]) / check[str(BASE)])
    return dict(
        relative_q75=round(float(np.quantile(gaps, 0.75)), 6),
        paired_sd=round(stdev(contrasts), 6),
        median_ns=int(median(times)),
    )


def main():
    start = perf_counter_ns()
    ids = [i for i, (h, w) in enumerate(GRID) if h * w * 4 <= CAP]
    blocks = []
    with threadpool_limits(limits=1):
        for seed in range(100, 112):
            job = Workload(seed)
            rng = random.Random(seed)
            panels = []
            for _ in range(3):
                panel = {}
                for i in rng.sample(ids, len(ids)):
                    x = job.measure(i)
                    if x["status"] != "ok":
                        raise RuntimeError(x)
                    panel[str(i)] = x["latency"]
                panels.append(panel)
            blocks.append(panels)
    print(
        json.dumps(
            dict(
                blocks=blocks, elapsed_ns=perf_counter_ns() - start, **estimate(blocks)
            )
        )
    )


if __name__ == "__main__":
    main()
