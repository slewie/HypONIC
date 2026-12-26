"""Repeat coordinator timings on the original search paths in a shuffled order."""

import json
import random
from statistics import median

import optuna

from . import development as dev
from . import report, search, transfer
from .transfer import ROOT

ORDERS = (65141, 65142, 65143)
FILE = ROOT / "timings.jsonl"


def schedule():
    # The horizons depend only on the task and budget, never on a winning run.
    source = json.loads((ROOT / "validation.json").read_bytes())
    for task, k, shape, batch, budgets, table, _ in dev.cases():
        if task == "router":
            table = [
                (v, x, s)
                for (v, x, _), s in zip(table, source["attempt_s"], strict=True)
            ]
        for seed, unique, method in dev.configurations(task, k):
            yield (
                ("development", task, k, seed, unique, method),
                shape,
                batch,
                table,
                max(budgets),
            )
    for name in transfer.PLAN["models"]:
        d = report.load(name)
        for task in transfer.TASKS:
            lookup = {
                r["id"]: transfer.observation(r, task, d["cap"]) for r in d["pass0"]
            }
            table = [lookup[i] for i in range(24)]
            for seed, unique, method in search.matrix(
                transfer.SEEDS, transfer.PLAN["methods"]
            ):
                yield (
                    (name, task, 0, seed, unique, method),
                    transfer.PLAN["shape"],
                    5,
                    table,
                    20,
                )


def key(group, row):
    return (
        group,
        row["task"],
        row.get("k", 0),
        row["seed"],
        row["unique"],
        row["method"],
    )


def inputs():
    files = [
        "paths.jsonl",
        "validation.json",
        "protocol.json",
        "smol.json",
        "qwen.json",
    ]
    return {f: transfer.text_digest(ROOT / f) for f in files}


def collect():
    original = {}
    for row in map(json.loads, (ROOT / "paths.jsonl").read_bytes().splitlines()):
        original[key("development", row)] = row
    for name in transfer.PLAN["models"]:
        for row in report.load(name)["paths"]:
            original[key(name, row)] = row
    jobs = list(schedule())
    saved = {k: [] for k in original}
    data = inputs()
    for order in ORDERS:
        print("Timing order", order, flush=True)
        for i, (ident, shape, batch, table, budget) in enumerate(
            random.Random(order).sample(jobs, len(jobs))
        ):
            if i and i % 1000 == 0:
                print(order, i, flush=True)
            group, task, k, seed, unique, method = ident
            r = search.walk(
                shape,
                seed,
                method,
                unique,
                budget,
                batch,
                table.__getitem__,
                constrained=task == "limited",
            )
            if any(r[field] != original[ident][field] for field in ("ids", "repairs")):
                raise ValueError(f"Different proposals for {ident}")
            saved[ident].append(r["cpu_us"][r["width"] - 1 :: r["width"]])
    if data != inputs():
        raise ValueError("Source changed during timing")
    lines = [dict(orders=ORDERS, inputs=data, optuna=optuna.__version__)]
    lines.extend([*ident, saved[ident]] for ident, *_ in jobs)
    FILE.write_text(
        "".join(json.dumps(line, separators=(",", ":")) + "\n" for line in lines),
        encoding="utf-8",
        newline="\n",
    )


def read():
    rows = iter(map(json.loads, FILE.read_bytes().splitlines()))
    info = next(rows)
    if info["inputs"] != inputs() or info["orders"] != list(ORDERS):
        raise ValueError("Timing inputs changed")
    result = {}
    for row in rows:
        *ident, times = row
        if tuple(ident) in result or len(times) != len(ORDERS):
            raise ValueError("Duplicate or incomplete timing series")
        result[tuple(ident)] = times
    return result


def apply(clocks, group, r):
    times = clocks[key(group, r)]
    width = r["width"]
    for series in times:
        if (
            len(series) * width != len(r["ids"])
            or series != sorted(series)
            or any(type(t) is not int or t < 0 for t in series)
        ):
            raise ValueError("Invalid coordinator timing")
    return dict(
        r,
        cpu_us=[
            median(values) for values in zip(*times, strict=True) for _ in range(width)
        ],
    )


if __name__ == "__main__":
    collect()
