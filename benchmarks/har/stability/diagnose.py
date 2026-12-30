"""Re-evaluate frozen choices along a matched path from CV to transfer."""

import argparse
import json
from math import fsum
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.compare import single_worker
from ..model import Fold, read_rows, require, ARCHIVE
from ..pilot import CONTROLS, choices, load, save
from ..report import DATA as PILOT, sensitivity
from ..search import METHODS, population, schedule
from .design import ORIGINAL, PEOPLE, layout, subjects
from .select import DESIGNS


def selections(folder, pin, panel, version):
    package, log = load(folder, pin)
    groups, test = layout(panel, version)
    details = package["details"]
    require(
        details["archive"] == ARCHIVE
        and details["groups"] == list(map(list, groups))
        and details["transfer"] == list(test),
        "Mismatched split",
    )
    runs = package["runs"]
    planned = [(m, d, -1) for m, d in CONTROLS]
    planned.extend((m, d, p) for p in range(6) for m, d in schedule(p))
    require(
        [(r["method"], r["d"], r["pair"]) for r in runs] == planned, "Schedule mismatch"
    )
    offset = 0
    idx = choices(runs)
    idx["Fixed1"] = runs[1]["first"] + 6
    for r in runs:
        n, d, m, p = r["n"], r["d"], r["method"], r["pair"]
        rows = log[offset : offset + n]
        scores = np.array([a["folds"] for a in rows])
        require(
            r["first"] == offset
            and scores.shape == (n, 3)
            and np.isfinite(scores).all(),
            "Trial accounting",
        )
        means = np.array([fsum(s) / 3 for s in scores])
        require(
            offset + int(means.argmin()) == r["index"]
            and np.isclose(means.min(), r["cv"], atol=1e-12, rtol=0),
            "Winner mismatch",
        )
        if m in METHODS:
            require(
                n == 120
                and np.array_equal([a["x"] for a in rows[:10]], population(p, d)),
                "Budget or initial points",
            )
        if m == "Random":
            for b in (10, 30, 60):
                idx[f"Prefix{b}-{d}-{p}"] = offset + int(means[:b].argmin())
        offset += n
    require(len(log) == offset <= 9093, "Unexpected call count")
    chosen = {k: log[i] for k, i in idx.items()}
    require(
        chosen["Center"]["x"] == [0.0] and chosen["Fixed1"]["x"] == [0.5],
        "Scalar controls",
    )
    return dict(pin=pin, calls=offset, sensitivity=sensitivity(log), rows=chosen)


def fit_basis(train, all_data):
    mu, sd = train.x.mean(0), train.x.std(0)
    sd[sd == 0] = 1
    x = (train.x - mu) / sd
    axes = np.linalg.svd(x, full_matrices=False)[2][:100].T
    return (all_data.x - mu) / sd @ axes


class Ridge:
    """Direct ridge solve, also valid when the PCA basis is held fixed."""

    def __init__(self, z, y, mask):
        self.x = z - z[mask].mean(0)
        self.offset = y[mask].mean(0)
        train = self.x[mask]
        self.gram = train.T @ train / len(train)
        self.cross = train.T @ (y[mask] - self.offset) / len(train)

    def predict(self, x):
        penalty = 10.0 ** (-2 + 4 * np.repeat(x, 100 // len(x)))
        weights = np.linalg.solve(self.gram + np.diag(penalty), self.cross)
        return self.x @ weights + self.offset


def subject_means(errors, people, ids):
    return [float(errors[people == p].mean()) for p in ids]


def predictions(data, groups, test, points):
    people, y = data.people, data.y
    dev = np.isin(people, subjects(groups))
    models = []
    for group in groups:
        valid = np.isin(people, group)
        mask = dev & ~valid
        train = data.subset(np.unique(people[mask]))
        z = fit_basis(train, data)
        models.append((valid, Ridge(z, y, mask), Ridge(z, y, dev)))

    full = Fold.fit(data.subset(subjects(groups)), data.subset(test))
    outer_people = people[~dev]
    results = {}
    for token, x in points.items():
        validation = np.zeros(len(y))
        unchanged = np.zeros(len(y))
        frozen = np.zeros(len(y))
        cv = []
        for valid, ten, fifteen in models:
            errors = ((ten.predict(x) - y) ** 2).sum(1)
            cv.append(float(errors[valid].mean()))
            validation[valid] = errors[valid]
            unchanged += errors / 3
            frozen += ((fifteen.predict(x) - y) ** 2).sum(1) / 3
        final = full.transfer(x, outer_people)
        results[token] = dict(
            cv=cv,
            people=subject_means(validation, people, subjects(groups)),
            ten=subject_means(unchanged, people, test),
            fixed=subject_means(frozen, people, test),
            full=[final["subjects"][str(p)][0] for p in test],
            accuracy=final["accuracy"],
        )
    return results


def panel_results(data, panel, picks):
    # Score the union, with no transfer-dependent choice of configurations.
    points = {
        tuple(r["x"]): np.array(r["x"]) for pick in picks for r in pick["rows"].values()
    }
    stages = [predictions(data, *layout(panel, v), points) for v in range(2)]
    result = []
    for v, pick in enumerate(picks):
        rows = {}
        for name, r in pick["rows"].items():
            token = tuple(r["x"])
            own = stages[v][token]
            require(
                np.allclose(own["cv"], r["folds"], rtol=0, atol=1e-10),
                "Direct and archived ridge losses differ",
            )
            other = stages[1 - v][token]
            require(
                np.allclose(own["full"], other["full"], rtol=0, atol=1e-12),
                "Different refits on the same people",
            )
            rows[name] = dict(**own, alternate=other["cv"], x=r["x"])
        result.append(dict(**pick, rows=rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    meta = json.loads((args.directory / "frozen.json").read_bytes())
    require(
        set(meta["results"]) == {f"{p}-{v}" for p, v in DESIGNS}, "Incomplete study"
    )
    picks = {}
    for p, v in DESIGNS:
        name = f"{p}-{v}"
        picks[p, v] = selections(
            args.directory / name, meta["results"][name]["pin"], p, v
        )
    picks[ORIGINAL, 0] = selections(
        PILOT, (PILOT / "selection.sha256").read_text().strip(), ORIGINAL, 0
    )
    panels = []
    with single_worker():
        sample = read_rows(args.archive, PEOPLE)
        for p in range(ORIGINAL + 1):
            panels.append(panel_results(sample, p, [picks[p, 0], picks[p, 1]]))
            print("Panel", p, "elapsed", round(perf_counter() - start, 1), flush=True)
    original = json.loads((PILOT / "transfer.json").read_bytes())
    for name, r in original["checks"].items():
        replay = panels[ORIGINAL][0]["rows"][name]
        require(
            abs(r["loss"] - np.mean(replay["full"])) < 1e-10
            and r["accuracy"] == replay["accuracy"],
            "Pilot replay mismatch",
        )
    print(
        save(
            args.output,
            dict(
                panels=panels,
                selection_seconds=meta["seconds"],
                forecast=meta["projection"],
                diagnostic_seconds=perf_counter() - start,
                counts=sample.counts(),
            ),
        )
    )


if __name__ == "__main__":
    main()
