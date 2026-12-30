"""Freeze decisions on development clients, then score held-out clients."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.har.validation.design import allow
from benchmarks.har.model import require
from .forecast import (
    GRID,
    PANELS,
    coefficients,
    errors,
    examples,
    groups,
    read,
    stats,
)

POLICIES = ("Keep", "Grouped", "Repeated", "Margin", "Conservative")
TIMES = (-2, 0, 1, 2, 3)


def validation(load, panel, t):
    parts = groups(panel, t)
    moments = stats(examples(load, t - 2))
    valid = examples(load, t - 1)
    oof = np.empty((5, 15, len(GRID)))
    for r, folds in enumerate(parts):
        for ids in folds:
            train = np.setdiff1d(np.arange(15), ids)
            beta = coefficients(moments, train, range(len(GRID)))
            oof[r, ids] = errors(valid, ids, beta)
    return oof


def choose(oof, panel, t, previous):
    require(
        oof.shape == (5, 15, len(GRID)) and np.isfinite(oof).all() and oof.min() >= 0,
        "Invalid CV scores",
    )
    by_fold = np.stack(
        [scores[g].mean(axis=1) for scores, g in zip(oof, groups(panel, t))]
    )
    means = by_fold.mean(axis=(0, 1))
    winner = int(means.argmin())
    if t == -2:
        return dict.fromkeys(POLICIES, winner)

    def evidence(i):
        return {"people": oof[:, :, i].mean(axis=0), "folds": by_fold[:, :, i].ravel()}

    margin = previous["Margin"]
    current = previous["Conservative"]
    return {
        "Keep": previous["Keep"],
        "Grouped": int(by_fold[0].mean(axis=0).argmin()),
        "Repeated": winner,
        "Margin": winner if means[winner] <= 0.99 * means[margin] else margin,
        "Conservative": winner
        if allow(evidence(winner), evidence(current))
        else current,
    }


def select(load):
    plan = []
    for p, ids in enumerate(PANELS):
        dev = load[ids[:15]]
        actions = {}
        for t in TIMES:
            oof = validation(dev, p, t)
            actions = choose(oof, p, t, actions)
            plan.append(dict(panel=p, t=t, actions=actions, oof=oof.tolist()))
    return plan


def audit(plan):
    expected = [(p, t) for p in range(len(PANELS)) for t in TIMES]
    require([(r["panel"], r["t"]) for r in plan] == expected, "Missing or unordered CV")
    actions = {}
    for row in plan:
        actions = choose(np.array(row["oof"]), row["panel"], row["t"], actions)
        require(actions == row["actions"], "Inconsistent choice")


def transfer(load, plan):
    audit(plan)
    outcomes = []
    for row in plan:
        t, p = row["t"], row["panel"]
        if t < 0:
            continue
        ids = PANELS[p]
        selected = sorted({0, *row["actions"].values()})
        moments = stats(examples(load[ids[:15]], t - 1))
        beta = coefficients(moments, np.arange(15), selected)
        outer = examples(load[ids[15:]], t)
        mae = errors(outer, np.arange(len(ids) - 15), beta)
        require(np.isfinite(mae).all(), "Invalid transfer scores")
        outcomes.append(dict(panel=p, t=t, settings=selected, mae=mae.tolist()))
    return outcomes


def freeze(path, plan):
    audit(plan)
    raw = json.dumps(plan, separators=(",", ":"), allow_nan=False).encode()
    with path.open("xb") as file:
        file.write(gzip.compress(raw, mtime=0))
    return sha256(raw).hexdigest()


def thaw(path, digest):
    raw = gzip.decompress(path.read_bytes())
    require(sha256(raw).hexdigest() == digest, "Changed decisions")
    return json.loads(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = args.output / "choices.json.gz"
    start = perf_counter()
    load = read(args.archive)
    with threadpool_limits(limits=1):
        ready = perf_counter()
        plan = select(load)
        selected = perf_counter()
        digest = freeze(frozen, plan)
        print("Frozen CV SHA-256", digest, flush=True)
        actions = thaw(frozen, digest)
        before = perf_counter()
        outcomes = transfer(load, actions)
        end = perf_counter()
    print(
        f"Read {ready - start:.3f}s, select {selected - ready:.3f}s, audit and transfer {end - before:.3f}s"
    )
    with (args.output / "transfer.json").open("x", encoding="utf-8") as file:
        json.dump({"digest": digest, "outcomes": outcomes}, file, allow_nan=False)


if __name__ == "__main__":
    main()
