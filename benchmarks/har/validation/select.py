"""Training-only phase. Store every proposal and validation score before transfer."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.compare import single_worker
from ..model import ARCHIVE, Fold, read_rows, require
from ..pilot import save
from ..search import optimize, population
from .design import PANELS, TASKS, allow, design

SLICES = {"Grouped": slice(0, 3), "Repeated": slice(0, 15), "LOSO": slice(15, 30)}
LIMIT = 1800


class Scorer:
    """Expand validation SSE once per fold. Preserve direct checks on held-out rows."""

    def __init__(self, train, valid):
        fold = Fold.fit(train, valid)
        self.x = fold.valid
        self.y = fold.actual - fold.mean
        self.ids = valid.people
        self.cross = fold.cross
        self.var = fold.variance
        self.const = np.sum(self.y**2) / len(self.y)
        self.linear = -2 * (self.cross * (self.x.T @ self.y)).sum(1) / len(self.y)
        self.quad = (self.x.T @ self.x) * (self.cross @ self.cross.T) / len(self.y)

    def errors(self, t):
        return ((self.x @ (t[:, None] * self.cross) - self.y) ** 2).sum(1)


def shrinkage(x):
    return 10.0 ** (-2 + 4 * np.repeat(x, 100 // len(x)))


class Validation:
    def __init__(self, dev, groups):
        self.ids = sorted(set(dev.people))
        self.folds = []
        self.setup = []
        for g in groups:
            start = perf_counter()
            train = dev.subset(sorted(set(self.ids) - set(g)))
            self.folds.append(Scorer(train, dev.subset(g)))
            self.setup.append(perf_counter() - start)
        self.var = np.stack([f.var for f in self.folds])
        self.linear = np.stack([f.linear for f in self.folds])
        self.const = np.array([f.const for f in self.folds])
        self.quad = np.stack([f.quad for f in self.folds])

    def losses(self, x, part):
        t = 1 / (self.var[part] + shrinkage(x))
        values = (
            self.const[part]
            + np.sum(self.linear[part] * t, axis=1)
            + np.einsum("ni,nij,nj->n", t, self.quad[part], t)
        )
        require(np.isfinite(values).all() and (values >= 0).all(), "Bad scores")
        return values

    def evidence(self, x, part):
        by_id = {p: [] for p in self.ids}
        scores = []
        for f in self.folds[part]:
            err = f.errors(1 / (f.var + shrinkage(x)))
            scores.append(float(err.mean()))
            for p in np.unique(f.ids):
                by_id[p].append(err[f.ids == p].mean())
        require(
            np.allclose(scores, self.losses(x, part), rtol=0, atol=1e-10),
            "Direct score mismatch",
        )
        n = sum(len(g) for g in by_id.values()) // len(by_id)
        require(n > 0 and all(len(s) == n for s in by_id.values()), "Missing person")
        return dict(
            x=list(x), folds=scores, people=[float(np.mean(z)) for z in by_id.values()]
        )


def search(val, method, d, pair, mode):
    part = SLICES[mode]
    start = perf_counter()
    trace = []

    def call(x):
        x = np.asarray(x)
        require(x.shape == (d,) and (abs(x) <= 1).all(), "Invalid trial")
        scores = val.losses(x, part)
        trace.append((x.tolist(), scores.tolist()))
        return float(scores.mean())

    reported = None
    if method == "Grid":
        for point in np.linspace(-1, 1, 9):
            call([point])
    else:
        reported = optimize(method, d, pair, call)
        require(
            len(trace) == 120
            and np.array_equal([x for x, _ in trace[:10]], population(pair, d)),
            "Initial points or budget",
        )
    scores = np.array([np.mean(row[1]) for row in trace])
    idx = int(scores.argmin())
    require(reported is None or reported == scores[idx], "Reported optimum")
    seconds = perf_counter() - start
    winner = val.evidence(trace[idx][0], part)
    return dict(index=idx, seconds=seconds, winner=winner), trace


def select(dev, panel):
    people, outer, groups = design(panel)
    require(set(dev.people) == set(people), "Participant leak")
    val = Validation(dev, groups)
    center = val.evidence([0.0], SLICES["Repeated"])
    other = val.evidence([0.5], SLICES["Repeated"])
    for d in (10, 50):
        for p in range(6):
            for point in population(p, d):
                val.evidence(point, slice(0, 30))
    tasks = []
    logs = []
    for method, d in TASKS:
        for p in [-1] if method == "Grid" else range(6):
            item = dict(method=method, d=d, pair=p)
            order = list(SLICES)
            shift = (panel + p + d) % 3
            traces = {}
            for mode in order[shift:] + order[:shift]:
                result, trace = search(val, method, d, p, mode)
                if method == "Random":
                    k = int(np.argmin([np.mean(s) for _, s in trace[:24]]))
                    result["short"] = val.evidence(trace[k][0], SLICES[mode])
                item[mode] = result
                traces[mode] = trace
            if method in ("Random", "Grid"):
                points = [[x for x, _ in traces[m]] for m in SLICES]
                require(points[0] == points[1] == points[2], "Candidate mismatch")
            winner = item["Repeated"]["winner"]
            item["accept"] = allow(winner, center)
            item["accept_alt"] = allow(winner, other)
            if method == "Random":
                item["accept_short"] = allow(item["Repeated"]["short"], center)
            tasks.append(item)
            logs.append(traces)
    return dict(
        panel=panel,
        outer=outer,
        groups=groups,
        setup=val.setup,
        center=center,
        other=other,
        tasks=tasks,
    ), logs


def worker(archive, path, panel):
    start = perf_counter()
    with single_worker():
        sample = read_rows(archive, design(panel)[0])
        loaded = perf_counter() - start
        result, logs = select(sample, panel)
        result["load"] = loaded
        result["trace"] = save(path / f"trials-{panel}.json.gz", logs)
        result["seconds"] = perf_counter() - start
        return save(path / f"selection-{panel}.json.gz", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    for name in ("OMP", "NUMEXPR", "OPENBLAS", "MKL"):
        os.environ[name + "_NUM_THREADS"] = "1"
    start = perf_counter()
    pins = [worker(args.archive, args.out, 0)]
    estimate = (perf_counter() - start) * 11
    print("Projected selection seconds", estimate, flush=True)
    require(estimate <= LIMIT, "Projection exceeded")
    with ProcessPoolExecutor(max_workers=6) as pool:
        for lo in range(1, len(PANELS), 6):
            jobs = [
                pool.submit(worker, args.archive, args.out, p)
                for p in PANELS[lo : lo + 6]
            ]
            pins.extend(job.result() for job in jobs)
            print(
                len(pins),
                "panels frozen after",
                round(perf_counter() - start, 1),
                "s",
                flush=True,
            )
            require(perf_counter() - start <= LIMIT, "Selection cap")
    print(
        save(
            args.out / "frozen.json",
            dict(
                archive=ARCHIVE,
                pins=pins,
                estimate=estimate,
                seconds=perf_counter() - start,
            ),
        )
    )


if __name__ == "__main__":
    main()
