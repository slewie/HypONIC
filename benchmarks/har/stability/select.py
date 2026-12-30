"""Freeze all 29 new sets of choices before transfer is evaluated."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from benchmarks.compare import single_worker
from ..model import ARCHIVE, Fold, read_rows, require
from ..pilot import CONTROLS, LIMIT, freeze, save
from ..search import run, schedule
from .design import ORIGINAL, layout, subjects

DESIGNS = [
    (p, v) for p in range(ORIGINAL + 1) for v in (0, 1) if (p, v) != (ORIGINAL, 0)
]
WORKERS = 6


def select(archive, root, panel, version):
    start = perf_counter()
    path = root / f"{panel}-{version}"
    path.mkdir()
    groups, hold = layout(panel, version)
    log, runs = [], []
    with single_worker():
        sample = read_rows(archive, subjects(groups))
        folds = [
            Fold.fit(
                sample.subset(sorted(set(subjects(groups)) - set(g))), sample.subset(g)
            )
            for g in groups
        ]
        details = dict(
            archive=ARCHIVE,
            groups=groups,
            transfer=hold,
            counts=sample.counts(),
            errors=[f.verify() for f in folds],
        )
        try:
            for m, d in CONTROLS:
                runs.append(run(m, d, -1, folds, log))
            for pair in range(6):
                for m, d in schedule(pair):
                    runs.append(run(m, d, pair, folds, log))
        except BaseException as exc:
            save(path / "partial.json.gz", dict(log=log, runs=runs, error=str(exc)))
            raise
        pin = freeze(path, log, runs, details)
    return dict(pin=pin, seconds=perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    for lib in ("OPENBLAS", "MKL", "NUMEXPR", "OMP"):
        os.environ[lib + "_NUM_THREADS"] = "1"
    start = perf_counter()
    first = select(args.archive, args.out, 0, 0)
    projection = first["seconds"] * (1 + 2 * 5)
    print("First design", first["seconds"], "projection", projection, flush=True)
    require(projection <= LIMIT, "Projection exceeded")
    results = {"0-0": first}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        # Bounded batches permit checking the wall clock before scheduling more.
        for start_id in range(1, len(DESIGNS), WORKERS):
            batch = DESIGNS[start_id : start_id + WORKERS]
            jobs = [pool.submit(select, args.archive, args.out, p, v) for p, v in batch]
            for (p, v), job in zip(batch, jobs):
                results[f"{p}-{v}"] = job.result()
            elapsed = perf_counter() - start
            print(
                len(results), "designs frozen after", round(elapsed, 1), "s", flush=True
            )
            require(elapsed < LIMIT, "Time cap")
    save(
        args.out / "frozen.json",
        dict(results=results, projection=projection, seconds=perf_counter() - start),
    )


if __name__ == "__main__":
    main()
