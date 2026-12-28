"""Run exactly the predeclared development pilot. Never open official test files."""

import argparse
import gzip
import json
import platform
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
import scipy

from benchmarks.compare import single_worker
from .model import ARCHIVE, DEV, GROUPS, TRANSFER, Fold, read_rows, require
from .search import run, schedule

LIMIT = 1800
CONTROLS = (("Sensitivity", 50), ("Grid", 1), ("LBFGSB", 10), ("LBFGSB", 50))


def save(file, content):
    data = (json.dumps(content, allow_nan=False, separators=(",", ":")) + "\n").encode()
    if file.suffix == ".gz":
        data = gzip.compress(data, compresslevel=5, mtime=0)
    with file.open("xb") as f:
        f.write(data)
    return sha256(data).hexdigest()


def key(r):
    return f"{r['method']}-{r['d']}-{r['pair']}"


def choices(runs):
    selected = {key(r): r["index"] for r in runs if r["method"] != "Sensitivity"}
    selected["Center"] = runs[1]["first"] + 4
    return selected


def freeze(path, log, runs, details):
    digest = save(path / "traces.json.gz", log)
    pinned = save(
        path / "selection.json",
        dict(details=details, runs=runs, selected=choices(runs), traces=digest),
    )
    with (path / "selection.sha256").open("x", encoding="ascii") as f:
        f.write(pinned + "\n")
    return pinned


def load(path, pinned):
    manifest = (path / "selection.json").read_bytes()
    require(sha256(manifest).hexdigest() == pinned, "Changed selection")
    package = json.loads(manifest)
    raw = (path / "traces.json.gz").read_bytes()
    require(sha256(raw).hexdigest() == package["traces"], "Changed trace")
    log = json.loads(gzip.decompress(raw))
    require(choices(package["runs"]) == package["selected"], "Changed choices")
    return package, log


def pilot(archive, path):
    path.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    log, runs = [], []
    checks = {}

    def elapsed():
        return perf_counter() - start

    def guard():
        if elapsed() > LIMIT:
            raise TimeoutError("HAR time cap")

    try:
        dev = read_rows(archive, DEV)
        folds = [
            Fold.fit(dev.subset(sorted(set(DEV) - set(group))), dev.subset(group))
            for group in GROUPS
        ]
        prep = elapsed()
        errors = [f.verify() for f in folds]
        details = dict(
            archive=ARCHIVE,
            groups=GROUPS,
            transfer=TRANSFER,
            environment=dict(
                python=platform.python_version(),
                platform=platform.system(),
                numpy=np.__version__,
                optuna=optuna.__version__,
                scipy=scipy.__version__,
            ),
            counts=dev.counts(),
            setup=prep,
            errors=errors,
            preflight=elapsed() - prep,
        )
        guard()
        for m, d in CONTROLS:
            runs.append(run(m, d, -1, folds, log))
            guard()
        require(min(log[runs[1]["first"] + 4]["folds"]) > 0, "Zero center loss")
        setup = elapsed()
        for p in range(6):
            for m, d in schedule(p):
                guard()
                runs.append(run(m, d, p, folds, log))
            if p == 0:
                projection = 1.5 * (
                    setup + 6 * (elapsed() - setup) + max(60, 2 * setup)
                )
                details["projection"] = projection
                print(
                    "Projected seconds including reserve:",
                    round(projection, 1),
                    flush=True,
                )
                require(projection <= LIMIT, "Projection exceeds budget")
            print("Finished pair", p + 1, "after", round(elapsed(), 2), "s", flush=True)
        guard()
        pinned = freeze(path, log, runs, details)
        print("Frozen selection", pinned, flush=True)
        package, log = load(path, pinned)
        guard()
        # First access to transfer rows. Reuse the same 15-person PCA for all
        # choices, solving ridge separately even for repeated winners.
        begin = perf_counter()
        other = read_rows(archive, TRANSFER)
        full = Fold.fit(dev, other)
        transfer_setup = perf_counter() - begin
        for name, index in package["selected"].items():
            guard()
            begin = perf_counter()
            check = full.transfer(np.array(log[index]["x"]), other.people)
            check.update(seconds=perf_counter() - begin, index=index)
            checks[name] = check
        require(checks["Center"]["loss"] > 0, "Zero transfer center")
        guard()
        save(
            path / "transfer.json",
            dict(
                selection=pinned,
                checks=checks,
                counts=other.counts(),
                setup=transfer_setup,
                elapsed=elapsed(),
            ),
        )
        guard()
        print(
            len(log),
            "evaluations,",
            len(checks),
            "checks,",
            round(elapsed(), 2),
            "seconds",
        )
    except BaseException as exc:
        save(
            path / "partial.json.gz",
            dict(error=str(exc), elapsed=elapsed(), runs=runs, log=log, checks=checks),
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with single_worker():
        pilot(args.archive, args.out)
