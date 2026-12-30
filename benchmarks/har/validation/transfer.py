"""Check every training trace, then score the frozen union on each outer panel."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.compare import single_worker
from ..stability.design import PEOPLE
from ..model import ARCHIVE, Fold, read_rows, require
from ..pilot import save
from ..search import population
from .design import PANELS, TASKS, allow, design
from .select import LIMIT, SLICES


def token(x):
    return tuple(np.repeat(x, 100 // len(x)))


def points(panel):
    for k in ("center", "other"):
        yield panel[k]["x"]
    for task in panel["tasks"]:
        for m in SLICES:
            yield task[m]["winner"]["x"]
            if task["method"] == "Random":
                yield task[m]["short"]["x"]


def check_evidence(e, d, n):
    x = np.array(e["x"])
    require(x.shape == (d,) and (abs(x) <= 1).all(), "Bad coordinates")
    for field, count in [("folds", n), ("people", 15)]:
        values = np.asarray(e[field])
        require(
            values.shape == (count,)
            and np.isfinite(values).all()
            and (values >= 0).all(),
            "Bad validation losses",
        )


def audit(panel, i, traces=None):
    _, outer, groups = design(i)
    require(
        panel["panel"] == i
        and tuple(panel["outer"]) == outer
        and [tuple(g) for g in panel["groups"]] == groups,
        "Unexpected split",
    )
    require(
        len(panel["setup"]) == 30 and min(panel["setup"]) > 0, "Missing preparation"
    )
    for name, x in (("center", 0.0), ("other", 0.5)):
        check_evidence(panel[name], 1, 15)
        require(panel[name]["x"] == [x], "Wrong incumbent")
    planned = [
        (method, d, p)
        for method, d in TASKS
        for p in ([-1] if method == "Grid" else range(6))
    ]
    require(
        [(r["method"], r["d"], r["pair"]) for r in panel["tasks"]] == planned,
        "Missing tasks",
    )
    if traces is not None:
        require(len(traces) == len(planned), "Trace count")
    for j, (r, (method, d, p)) in enumerate(zip(panel["tasks"], planned)):
        require(
            r["accept"] == allow(r["Repeated"]["winner"], panel["center"])
            and r["accept_alt"] == allow(r["Repeated"]["winner"], panel["other"]),
            "Fallback mismatch",
        )
        if method == "Random":
            require(
                r["accept_short"] == allow(r["Repeated"]["short"], panel["center"]),
                "Short fallback mismatch",
            )
        for mode, part in SLICES.items():
            n = part.stop - part.start
            record = r[mode]
            budget = 9 if method == "Grid" else 120
            require(
                0 <= record["index"] < budget and record["seconds"] > 0, "Missing run"
            )
            labels = [("winner", budget)]
            if method == "Random":
                labels.append(("short", 24))
            for label, _ in labels:
                check_evidence(record[label], d, n)
            if traces is None:
                continue
            trace = traces[j][mode]
            x = np.array([v[0] for v in trace])
            y = np.array([v[1] for v in trace])
            require(
                x.shape == (budget, d)
                and (abs(x) <= 1).all()
                and y.shape == (budget, n)
                and np.isfinite(y).all()
                and (y >= 0).all(),
                "Invalid observations",
            )
            if method == "Grid":
                require(np.array_equal(x[:, 0], np.linspace(-1, 1, 9)), "Grid")
            else:
                require(np.array_equal(x[:10], population(p, d)), "Paid starts")
            for label, b in labels:
                idx = int(y[:b].mean(1).argmin())
                require(
                    (label != "winner" or record["index"] == idx)
                    and np.array_equal(record[label]["x"], x[idx])
                    and np.allclose(record[label]["folds"], y[idx], rtol=0, atol=1e-10),
                    "Selection mismatch",
                )
        if traces is not None and method in ("Grid", "Random"):
            require(
                all(
                    [t[0] for t in traces[j][m]] == [t[0] for t in traces[j]["Grouped"]]
                    for m in SLICES
                ),
                "Unmatched trials",
            )


def frozen(folder):
    meta = json.loads((folder / "frozen.json").read_bytes())
    require(
        meta["archive"] == ARCHIVE
        and len(meta["pins"]) == len(PANELS)
        and max(meta["seconds"], meta["estimate"]) <= LIMIT,
        "Budget or selection manifest",
    )
    panels = []
    for i, pin in enumerate(meta["pins"]):
        raw = (folder / f"selection-{i}.json.gz").read_bytes()
        require(sha256(raw).hexdigest() == pin, "Changed choices")
        panel = json.loads(gzip.decompress(raw))
        raw = (folder / f"trials-{i}.json.gz").read_bytes()
        require(sha256(raw).hexdigest() == panel["trace"], "Changed log")
        audit(panel, i, json.loads(gzip.decompress(raw)))
        panels.append(panel)
    return meta, panels


def measure(sample, panel):
    dev, outer, _ = design(panel["panel"])
    valid = sample.subset(outer)
    start = perf_counter()
    model = Fold.fit(sample.subset(dev), valid)
    setup = perf_counter() - start
    choices = {token(x): x for x in points(panel)}
    checks = []
    for x in choices.values():
        start = perf_counter()
        result = model.transfer(np.array(x), valid.people)
        checks.append(dict(x=x, seconds=perf_counter() - start, **result))
    return dict(setup=setup, checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    meta, panels = frozen(args.folder)
    print(
        "All selections verified after",
        round(perf_counter() - start, 1),
        "s",
        flush=True,
    )
    with single_worker():
        sample = read_rows(args.archive, PEOPLE)
        for i, panel in enumerate(panels):
            panel["transfer"] = measure(sample, panel)
            require(perf_counter() - start < 600, "Transfer cap")
            if (i + 1) % 7 == 0:
                print(
                    i + 1,
                    "panels checked",
                    round(perf_counter() - start, 1),
                    "s",
                    flush=True,
                )
    print(
        save(
            args.output,
            dict(meta=meta, panels=panels, transfer_seconds=perf_counter() - start),
        )
    )
