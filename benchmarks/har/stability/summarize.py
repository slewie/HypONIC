"""Audit stored measurements and generate tables without re-running HAR."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import median

import numpy as np

from ..report import decide
from ..model import require
from ..search import METHODS
from .design import ORIGINAL, layout, subjects

ARCHIVE = Path(__file__).with_name("panels.json.gz")
STAGES = ("cv", "people", "ten", "fixed", "full", "alternate")
CONTROLS = ("Grid-1--1", "LBFGSB-10--1", "LBFGSB-50--1")
SERIES = (*METHODS, "Prefix10", "Prefix30", "Prefix60")


def names(method, d):
    return [f"{method}-{d}-{p}" for p in range(6)]


def choices():
    return [
        name for method in METHODS for d in (10, 50) for name in names(method, d)
    ] + list(CONTROLS)


def read(path=ARCHIVE):
    with gzip.open(path) as file:
        data = json.load(file)
    require(len(data["panels"]) == ORIGINAL + 1, "Missing panels")
    expected = set(choices()) | {"Center", "Fixed1"}
    for m in SERIES:
        for d in (10, 50):
            expected.update(names(m, d))
    pins = set()
    for i, panel in enumerate(data["panels"]):
        require(len(panel) == 2, "Missing inner assignment")
        for v, version in enumerate(panel):
            require(version["rows"].keys() == expected, "Incomplete choices")
            require(
                version["pin"] not in pins and len(version["pin"]) == 64,
                "Duplicate study",
            )
            pins.add(version["pin"])
            rows = version["rows"]
            require(
                rows["Center"]["x"] == [0.0] and rows["Fixed1"]["x"] == [0.5],
                "Scalar controls",
            )
            for r in rows.values():
                for stage, n in zip(STAGES, (3, 15, 6, 6, 6, 3)):
                    values = np.array(r[stage])
                    require(
                        values.shape == (n,)
                        and np.isfinite(values).all()
                        and (values >= 0).all(),
                        "Bad loss",
                    )
                require(0 <= r["accuracy"] <= 1, "Bad accuracy")
            for control in ("Center", "Fixed1"):
                other = panel[1 - v]["rows"][control]
                require(
                    rows[control]["full"] == other["full"]
                    and rows[control]["alternate"] == other["cv"],
                    "Unmatched control",
                )
    return data


def mean(row, stage):
    return float(np.mean(row[stage]))


def quality(version, m):
    r = version["rows"]
    active, share = version["sensitivity"]

    def vector(method, d):
        return np.array([mean(r[k], "full") for k in names(method, d)])

    acc = median(r[k]["accuracy"] for k in names(m, 50))
    g10, g50, delta, pairs, own, grid, passed = decide(
        vector(m, 10),
        vector(m, 50),
        vector("TPE", 10),
        vector("TPE", 50),
        mean(r["Center"], "full"),
        mean(r["Grid-1--1"], "full"),
        100 * (acc - r["Grid-1--1"]["accuracy"]),
        False,
        active >= 25 and share <= 0.8,
    )
    return dict(
        g10=median(g10),
        g50=median(g50),
        delta=median(delta),
        joint=int(sum(pairs)),
        own=own,
        grid=grid,
        accuracy_pp=100 * (acc - r["Grid-1--1"]["accuracy"]),
        quality_only=int(passed),
    )


def summary(panel, v, version):
    rows = version["rows"]
    center = rows["Center"]
    all_winners = choices()
    out = dict(
        panel=panel,
        inner=v,
        held=" ".join(map(str, layout(panel, v)[1])),
        active=version["sensitivity"][0],
        top5=version["sensitivity"][1],
        grid_log10=-2 + 4 * rows["Grid-1--1"]["x"][0],
        center_loss=mean(center, "full"),
        center_accuracy=center["accuracy"],
    )
    for stage in STAGES:
        gain = [mean(center, stage) - mean(rows[k], stage) for k in all_winners]
        out["gain_" + stage] = np.mean(gain)
        out["wins_" + stage] = sum(x > 1e-12 for x in gain)
    for stop in (10, 50):
        require(
            all(len(rows[k]["x"]) == stop for m in SERIES for k in names(m, stop)),
            "Dimension mismatch",
        )
    out["accuracy_wins"] = sum(
        rows[k]["accuracy"] > center["accuracy"] for k in all_winners
    )
    for m in ("ACO", "GWO"):
        out.update({m + "_" + k: value for k, value in quality(version, m).items()})
    return out


def aggregates(panel, v, version):
    rows = version["rows"]
    center = rows["Center"]
    groups = [(m, d, names(m, d)) for m in SERIES for d in (10, 50)]
    groups.extend([(m.split("-")[0], int(m.split("-")[1]), [m]) for m in CONTROLS])
    groups.extend(
        [("Fixed1", 1, ["Fixed1"]), ("Center", 1, ["Center"]), ("All", 0, choices())]
    )
    for m, d, keys in groups:
        r = dict(panel=panel, inner=v, method=m, d=d)
        for stage in STAGES:
            r[stage] = np.mean(
                [mean(center, stage) - mean(rows[k], stage) for k in keys]
            )
        r["accuracy_pp"] = 100 * (
            np.mean([rows[k]["accuracy"] for k in keys]) - center["accuracy"]
        )
        yield r


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()}
            )


def participants(i, v, version):
    rows = version["rows"]
    groups, held = layout(i, v)
    for stage, ids in (("people", subjects(groups)), ("full", held)):
        for j, p in enumerate(ids):
            base = rows["Center"][stage][j]
            yield dict(
                panel=i,
                inner=v,
                stage=stage,
                person=p,
                center=base,
                gain=base - np.mean([rows[k][stage][j] for k in choices()]),
                fixed1_gain=base - rows["Fixed1"][stage][j],
            )


def tables(data, directory):
    directory.mkdir(exist_ok=True, parents=True)
    split, methods, people = [], [], []
    for i, panel in enumerate(data["panels"]):
        for v, version in enumerate(panel):
            split.append(summary(i, v, version))
            methods.extend(aggregates(i, v, version))
            people.extend(participants(i, v, version))
    write(directory / "splits.csv", split)
    write(directory / "methods.csv", methods)
    write(directory / "participants.csv", people)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    tables(read(args.archive), args.out)
