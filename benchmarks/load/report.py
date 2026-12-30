"""Audit the archived replay and price each policy as a separate deployment."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.har.model import require
from .forecast import DAYS, PANELS
from .replay import POLICIES, audit, thaw

DATA = Path(__file__).parent / "data"
RULE = "Conservative"
MULTIPLE = dict(Keep=0, Grouped=1, Repeated=5, Margin=5, Conservative=5, Seasonal=0)


def read_data(directory):
    archive = json.loads((directory / "transfer.json").read_text(encoding="utf-8"))
    plan = thaw(directory / "choices.json.gz", archive["digest"])
    audit(plan)
    outcomes = archive["outcomes"]
    keys = [(p, t) for p in range(len(PANELS)) for t in range(4)]
    require([(r["panel"], r["t"]) for r in outcomes] == keys, "Missing transfer")
    totals = {s: np.empty((len(PANELS), 4)) for s in MULTIPLE}
    changes = {s: np.zeros((len(PANELS), 4), dtype=bool) for s in MULTIPLE}
    for result in outcomes:
        p, t = result["panel"], result["t"]
        index = 5 * p + t + 1
        current = plan[index]["actions"]
        previous = plan[index - 1]["actions"]
        ids = result["settings"]
        require(ids == sorted({0, *current.values()}), "Unexpected refit")
        mae = np.array(result["mae"])
        require(
            mae.shape == (len(PANELS[p]) - 15, len(ids))
            and np.isfinite(mae).all()
            and mae.min() >= 0,
            "Invalid MAE",
        )
        by_id = dict(zip(ids, mae.sum(axis=0) * 24 * DAYS))
        for s in POLICIES:
            changes[s][p, t] = current[s] != previous[s]
            totals[s][p, t] = by_id[current[s]]
        totals["Seasonal"][p, t] = by_id[0]
    require(totals["Keep"].min() > 0, "Zero Keep loss")
    return totals, changes, plan


def metrics(values, keep, changed, multiple):
    block = 100 * (1 - values / keep)
    weights = keep / keep.sum(axis=1, keepdims=True)
    gains = (weights * block).sum(axis=1)
    switch = 0.1 * (weights * changed).sum(axis=1)
    overhead = switch + 0.05 * multiple
    net = gains - overhead
    loo = (net.sum() - net) / (len(net) - 1)
    return dict(
        gross=gains.mean(),
        median=np.median(gains),
        positive=int((gains > 0).sum()),
        net=net.mean(),
        double=(gains - 2 * overhead).mean(),
        pooled=100 * (1 - values.sum() / keep.sum()),
        kwh=values.sum(),
        harm=int((values > 1.01 * keep).sum()),
        useful=int((values < 0.99 * keep).sum()),
        changed=int(changed.sum()),
        scores=57 * multiple * keep.size,
        blocks=block.mean(axis=0).tolist(),
        low=loo.min(),
        high=loo.max(),
        break_even=(gains - switch).mean() / multiple if multiple else None,
    )


def largest_miss(values, plan, rejected):
    """Post hoc diagnostic. Only compare genuinely refused proposals."""
    excess = values[RULE] - values["Repeated"]
    if not np.any(rejected & (excess > 0)):
        return None
    index = np.argmax(np.where(rejected, excess, -np.inf))
    p, t = map(int, np.unravel_index(index, excess.shape))
    row = plan[5 * p + 1 + t]
    oof = np.array(row["oof"])
    old = oof[:, :, row["actions"][RULE]]
    diff = old - oof[:, :, row["actions"]["Repeated"]]
    return dict(
        panel=p,
        block=t,
        excess_kwh=excess[p, t],
        cv_gain=100 * diff.mean() / old.mean(),
        clients=int((diff.mean(axis=0) > 0).sum()),
        repeats=int((diff.mean(axis=1) > 0).sum()),
        gross_without={
            s: np.delete(100 * (1 - values[s].sum(1) / values["Keep"].sum(1)), p).mean()
            for s in POLICIES
        },
    )


def evaluate(directory=DATA):
    values, changes, plan = read_data(directory)
    table = {
        s: metrics(values[s], values["Keep"], changes[s], m)
        for s, m in MULTIPLE.items()
    }
    c = table[RULE]
    harm = table["Repeated"]["harm"]
    checks = {
        "net_floor": c["net"] >= 0.5,
        "best_net": c["net"]
        > max(table[s]["net"] for s in ("Grouped", "Repeated", "Margin")),
        "risk": harm > 0 and c["harm"] <= 0.75 * harm,
        "robust": c["low"] > 0 and c["double"] > 0,
    }
    # The proposal differs from the fallback iff it was rejected and distinct.
    rejected = np.array(
        [r["actions"][RULE] != r["actions"]["Repeated"] for r in plan if r["t"] >= 0]
    ).reshape(len(PANELS), 4)
    require(not np.any(rejected & changes[RULE]), "Unexpected fallback")
    proposal = values["Repeated"][rejected]
    fallback = values[RULE][rejected]
    return dict(
        policies=table,
        checks={key: bool(value) for key, value in checks.items()},
        rejected=int(rejected.sum()),
        prevented=int((proposal > 1.01 * fallback).sum()),
        missed=int((proposal < 0.99 * fallback).sum()),
        avoided_kwh=float((proposal - fallback).sum()),
        largest_miss=largest_miss(values, plan, rejected),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DATA)
    print(
        json.dumps(evaluate(parser.parse_args().directory), indent=2, allow_nan=False)
    )
