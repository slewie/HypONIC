"""Check stored winners and pairings before deriving every comparison."""

import argparse
import csv
import gzip
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import binom

from benchmarks.legacy.repeat import holm
from .design import (
    BUDGETS,
    CELLS,
    EXTRAS,
    METHODS,
    PAIRS,
    PILOT,
    PRIMARY,
    landscape,
    seed,
)
from .run import BATCH, digest, worker

DATA = Path(__file__).parent / "data"
CONTROLS = ("Random", "TPE")
FOCUS = ("ACO", "GWO")


def validate(case, runs):
    d, pair = case[-2:]
    expected = {f"{m}-{b}": b for m, b in product(METHODS, BUDGETS)}
    expected.update({m: PRIMARY for m in (*EXTRAS, "NearSource", "FarSource")})
    if runs.keys() != expected.keys():
        raise ValueError("Incomplete run set")
    _, target = landscape(*case)
    for name, b in expected.items():
        row = runs[name]
        prior = name.endswith("Source")
        initial = np.random.default_rng(seed(d, pair, 3 if prior else 2)).uniform(
            -1, 1, (BATCH, d)
        )
        if name in ("Near", "Far"):
            initial[0] = runs[name + "Source"]["point"]
        loss = (
            landscape(*case, source=name.removesuffix("Source"))[1] if prior else target
        )
        point = np.array(row["point"])
        k = row["best"]
        if (
            row["n"] != b
            or not 0 <= k < b
            or not BATCH <= row["unique"] <= b
            or row["start"] != digest(initial)
            or len(bytes.fromhex(row["trace"])) != 32
            or point.shape != (d,)
            or not np.all(np.abs(point) <= 1)
            or (k < BATCH and not np.array_equal(point, initial[k]))
            or not np.isclose(loss(point), row["error"], rtol=1e-9, atol=1e-14)
            or row["error"] <= 0
        ):
            raise ValueError(f"Invalid record {case} {name}")
    for m in set(METHODS) - {"GWO"}:
        values = [runs[f"{m}-{b}"]["error"] for b in BUDGETS]
        if values != sorted(values, reverse=True):
            raise ValueError("Prefix best got worse")
    if runs["Hybrid"]["error"] > runs["ACO-60"]["error"]:
        raise ValueError("Hybrid lost incumbent")


def read(path, cases, replay):
    with gzip.open(path) as f:
        archive = json.load(f)
    if [tuple(row["case"]) for row in archive["blocks"]] != list(cases):
        raise ValueError("Missing, repeated or unexpected blocks")
    data = {}
    for row in archive["blocks"]:
        case = tuple(row["case"])
        runs = row["runs"]
        validate(case, runs)
        if replay and worker(case)["runs"] != runs:
            raise ValueError(f"Replay mismatch at {case}")
        data[case] = {m: r["error"] for m, r in runs.items()}
    return data


def compare(x, y):
    # With 20 independent pairs, order statistics 6 and 15 give 95.86%
    # marginal coverage for a continuous median. No simultaneous CI claim.
    reduction = np.sort(100 * (1 - x / y))
    successes = int(np.sum(x < 0.9 * y))
    return dict(
        wins=int(np.sum(x < y)),
        ties=int(np.sum(x == y)),
        losses=int(np.sum(x > y)),
        useful=successes,
        median_pct=np.median(reduction),
        lo_pct=reduction[5],
        hi_pct=reduction[14],
    )


def comparisons(data):
    rows, primary = [], []
    for shape, axes, d in CELLS:

        def errors(name):
            return np.array([data[shape, axes, d, p][name] for p in PAIRS])

        def add(m, ref, b, rb):
            candidate = m if m in EXTRAS else f"{m}-{b}"
            stats = compare(errors(candidate), errors(f"{ref}-{rb}"))
            row = dict(
                shape=shape,
                axes=axes,
                d=d,
                method=m,
                budget=b,
                control=ref,
                control_budget=rb,
                source_calls=PRIMARY if m in ("Near", "Far") else 0,
                **stats,
                p=None,
                holm=None,
            )
            if m in FOCUS and b == PRIMARY:
                row["p"] = float(binom.sf(row["useful"] - 1, len(PAIRS), 0.5))
                primary.append(row)
            rows.append(row)

        for b, m, ref in product(BUDGETS, METHODS, CONTROLS):
            if m != ref:
                add(m, ref, b, b)
        for ref in ("ACO", "Local"):
            add("Hybrid", ref, PRIMARY, PRIMARY)
        for m, b in product(("Near", "Far"), (PRIMARY, 2 * PRIMARY)):
            add(m, "ACO", PRIMARY, b)
    for row, p in zip(primary, holm([r["p"] for r in primary]), strict=True):
        row["holm"] = p
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    read(args.data / "pilot.json.gz", PILOT, args.replay)
    cases = [(*cell, pair) for cell in CELLS for pair in PAIRS]
    data = read(args.data / "study.json.gz", cases, args.replay)
    rows = comparisons(data)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: format(v, ".10g") if isinstance(v, float) else v
                    for k, v in row.items()
                }
            )
    print(
        len(data),
        "blocks,",
        len(rows),
        "comparisons,",
        sum(r["holm"] is not None for r in rows),
        "primary",
    )


if __name__ == "__main__":
    main()
