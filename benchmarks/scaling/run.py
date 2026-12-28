"""Run one paired block per worker. No applied data or fitted estimators."""

import argparse
import gzip
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import optuna

import hyponic as hp
from benchmarks.applied.adapters import _tpe
from benchmarks.compare import single_worker
from .design import BUDGETS, CELLS, METHODS, PAIRS, PILOT, PRIMARY, landscape, seed

BATCH = 10


class WarmACO(hp.ACO):
    """Use exactly one archive point, consuming the usual random draws."""

    def _create_population(self):
        points = super()._create_population()
        points[0] = self.archive
        return points


def local(points, scores, budget, call, order):
    best = int(np.argmin(scores))
    center = points[best].copy()
    value = scores[best]
    for offsets in range(0, (budget - len(points)) // 2, BATCH // 2):
        batch = []
        for i in range(BATCH // 2):
            sweep, axis = divmod(offsets + i, len(order))
            for sign in (1, -1):
                x = center.copy()
                j = order[axis]
                x[j] = np.clip(x[j] + sign * 0.5 ** (1 + sweep), -1, 1)
                batch.append(x)
        results = [call(x) for x in batch]
        k = int(np.argmin(results))
        if results[k] < value:
            center, value = batch[k], results[k]


def trace(method, d, pair, loss, budget, archive=None, source=False):
    key = seed(d, pair, 3 if source else 2)
    initial = np.random.default_rng(key).uniform(-1, 1, (BATCH, d))
    if archive is not None:
        initial[0] = archive
    points, scores = [], []

    def call(x):
        point = np.array(x, dtype=float, copy=True)
        if point.shape != (d,) or not np.all(np.abs(point) <= 1):
            raise ValueError("Invalid proposal")
        points.append(point)
        scores.append(loss(point))
        return scores[-1]

    if method == "TPE":
        _tpe(initial, (-1.0, 1.0), budget, call, seed(d, pair, 4))
    elif method == "Local":
        for point in initial:
            call(point)
    else:
        cap = budget // 2 if method == "Hybrid" else budget
        cls = (
            WarmACO
            if archive is not None
            else getattr(hp, "ACO" if method == "Hybrid" else method)
        )
        solver = cls(epoch=cap, population_size=BATCH, seed=key, max_evals=cap)
        if archive is not None:
            solver.archive = archive
        point, value = solver.solve(
            dict(fit_func=call, minmax="min", lb=[-1.0] * d, ub=[1.0] * d)
        )
        if (
            solver.n_evals != cap
            or len(points) != cap
            or solver.n_failures
            or value != min(scores)
            or not np.array_equal(point, points[np.argmin(scores)])
        ):
            raise ValueError(f"{method} returned inconsistent results")
    if method in ("Local", "Hybrid"):
        order = np.random.default_rng(seed(d, pair, 5)).permutation(d)
        local(points, scores, budget, call, order)
    if (
        len(scores) != budget
        or not np.isfinite(scores).all()
        or not np.array_equal(points[:BATCH], initial)
    ):
        raise ValueError(f"{method} invalid budget, score or initialization")
    return np.array(points), np.array(scores)


def digest(points):
    return sha256(points.astype("<f8").tobytes()).hexdigest()


def summary(points, scores):
    k = int(np.argmin(scores))
    return dict(
        n=len(scores),
        unique=len(set(map(tuple, points))),
        start=digest(points[:BATCH]),
        trace=digest(np.column_stack((points, scores))),
        best=k,
        point=points[k].tolist(),
        error=float(scores[k]),
    )


def block(case):
    _, _, d, pair = case
    begin = time.perf_counter()
    _, loss = landscape(*case)
    runs = {}
    for method in METHODS:
        if method == "GWO":
            for b in BUDGETS:
                runs[f"GWO-{b}"] = summary(*trace(method, d, pair, loss, b))
        else:
            points, scores = trace(method, d, pair, loss, max(BUDGETS))
            for b in BUDGETS:
                runs[f"{method}-{b}"] = summary(points[:b], scores[:b])
    hybrid = trace("Hybrid", d, pair, loss, PRIMARY)
    if summary(*(v[: PRIMARY // 2] for v in hybrid)) != runs["ACO-60"]:
        raise ValueError("Hybrid diverged before the switch")
    runs["Hybrid"] = summary(*hybrid)
    for name in ("Near", "Far"):
        _, prior = landscape(*case, source=name)
        prev = summary(*trace("ACO", d, pair, prior, PRIMARY, source=True))
        runs[name + "Source"] = prev
        runs[name] = summary(
            *trace("ACO", d, pair, loss, PRIMARY, archive=prev["point"])
        )
    return dict(case=case, runs=runs, seconds=time.perf_counter() - begin)


def worker(case):
    with single_worker():
        return block(case)


def write(path, data):
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    with path.open("xb") as f:
        f.write(gzip.compress(raw, mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "study"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / (args.stage + ".json.gz")
    if path.exists():
        raise FileExistsError(path)
    env = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        optuna=optuna.__version__,
    )
    if args.stage == "pilot":
        blocks = [worker(case) for case in PILOT]
        seconds = max(r["seconds"] for r in blocks) * len(CELLS) * len(PAIRS) * 2 / 8
        print("Pilot times", [r["seconds"] for r in blocks], "projection", seconds)
        write(path, dict(env=env, blocks=blocks, projection=seconds))
        return
    with gzip.open(args.out / "pilot.json.gz") as f:
        pilot = json.load(f)
    if (
        pilot["env"] != env
        or not 0 < pilot["projection"] < 1200
        or [tuple(r["case"]) for r in pilot["blocks"]] != PILOT
    ):
        raise ValueError("Pilot gate failed")
    for library in ("OPENBLAS", "MKL", "OMP", "NUMEXPR"):
        os.environ[library + "_NUM_THREADS"] = "1"
    cases = [(*cell, pair) for cell in CELLS for pair in PAIRS]
    start = time.perf_counter()
    blocks = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, result in enumerate(pool.map(worker, cases), 1):
            blocks.append(result)
            if i % 20 == 0:
                print(
                    i, "blocks", round(time.perf_counter() - start, 1), "s", flush=True
                )
    write(path, dict(env=env, blocks=blocks, seconds=time.perf_counter() - start))


if __name__ == "__main__":
    main()
