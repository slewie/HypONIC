"""Frozen selection uses paid observations only. Scoring happens separately."""

from collections import defaultdict
from math import ceil, isfinite
from statistics import mean

from .ledger import PLAN
from .workload import BASE, CAP


def usable(row):
    return row["status"] == "ok" and row["peak"] <= CAP


def leaders(rows):
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["config"]].append(row)
    ranked = sorted(
        (mean(r["latency"] for r in group), config)
        for config, group in by_id.items()
        if all(map(usable, group))
    )
    return ranked[:2]


def decide(rows, rule, close=PLAN["close"]):
    """Return a reason and the exact IDs to remeasure, if any."""
    if rule not in PLAN["rules"]:
        raise ValueError("Invalid rule")
    if rule == "ordinary":
        return "explore", []
    top = leaders(rows)
    if len(top) < 2:
        return "insufficient", []
    (a, first), (b, second) = top
    if rule == "fixed":
        return "fixed", [first, second]
    if close is None or not isfinite(close) or close < 0:
        return "uncalibrated", []
    if (b - a) / a <= close:
        return "close", [first, second]
    return "separated", []


def shortlist(rows):
    return [config for _, config in leaders(rows)]


def score(bill, checked, requests=PLAN["requests"]):
    """Evaluate the frozen answer. A failed transfer keeps all sunk costs."""
    rows = bill["rows"]
    finalists = shortlist(rows)
    winner = finalists[0] if finalists else None
    if BASE not in checked:
        raise ValueError("Missing feasible baseline")
    baseline = checked[BASE]
    service = checked.get(winner, baseline)
    bound = min(checked.values()) * (1 + PLAN["near"])
    good = {i for i, t in checked.items() if t <= bound}
    hits = [r["completed"] for r in rows if usable(r) and r["config"] in good]
    cost = bill["cost"]
    return dict(
        attempts=len(rows),
        unique=len({r["config"] for r in rows}),
        errors=sum(r["status"] != "ok" for r in rows),
        violations=sum(r["status"] == "ok" and not usable(r) for r in rows),
        repeats=sum(r["role"] == "repeat" for r in rows),
        seen=bool(hits),
        top=bool(good.intersection(finalists)),
        won=winner in good,
        target=min(hits, default=None),
        winner=winner,
        confirmed=winner in checked,
        fallback=winner not in checked,
        retained=winner not in checked or winner == BASE,
        baseline=baseline,
        service=service,
        cost=cost,
        saving=requests * (baseline - service) - cost,
        payback=ceil(cost / (baseline - service)) if baseline > service else None,
    )


def allocation(prefix, rule, available):
    """Allocate at most the two remaining slots. available is in proposal order."""
    if len(prefix) != PLAN["budget"] - PLAN["reserve"]:
        raise ValueError("Unexpected prefix length")
    reason, repeats = decide(prefix, rule)
    if repeats:
        return reason, repeats
    seen = {r["config"] for r in prefix}
    unseen = [i for i in dict.fromkeys(available) if i not in seen]
    return (reason if unseen else "exhausted"), unseen[: PLAN["reserve"]]
