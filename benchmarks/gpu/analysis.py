"""Rebuild the GEMM tables without importing a GPU runtime."""

import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import median

from .protocol import (
    BUDGET,
    METHODS,
    SEEDS,
    SHARED_BYTES,
    SLOWDOWN,
    SOURCES,
    grid,
)
from .provenance import load_series
from .validation import check_device, check_monitor, check_path, number, require, verify


def references(rows, eligible):
    keys = set(product(SEEDS, [*eligible, None]))
    require(
        len(rows) == len(keys) and {(r["seed"], r["tile"]) for r in rows} == keys,
        "Incomplete verification",
    )
    order = []
    for seed in SEEDS:
        indices = sorted(eligible) + [None]
        Random(1000 + seed).shuffle(indices)
        order.extend((seed, i) for i in indices)
    require(
        [(r["seed"], r["tile"]) for r in rows] == order, "Unexpected verification order"
    )
    for seed in SEEDS:
        block = [r for r in rows if r["seed"] == seed]
        if "device" in block[0]:
            check_device(block[0]["device"])
        check_monitor(block, required="device" in block[0])
    for row in rows:
        require(
            type(row["seed"]) is int
            and (row["tile"] is None or type(row["tile"]) is int),
            "Invalid verification key",
        )
        verify(row)
    result = {}
    for i in [*eligible, None]:
        samples = [r["us"] for r in rows if r["tile"] == i]
        if None not in samples:
            result[i] = median(samples)
    require(None in result, "Missing torch reference")
    return result


def fastest(times):
    return min((v for k, v in times.items() if k is not None), default=0)


def inspect_run(run, times, eligible, scale):
    require(
        run["method"] in METHODS
        and run["mode"] in ("cold", "warm")
        and type(run["seed"]) is int
        and run["seed"] in SEEDS,
        "Invalid run key",
    )
    require(number(run["ms"]) and run["ms"] > 0, "Invalid search time")
    trials = run["trials"]
    if "device" in run:
        check_device(run["device"])
    check_monitor(trials, required="device" in run)
    require(
        all(type(t["tile"]) is int for t in trials)
        and (run["winner"] is None or type(run["winner"]) is int),
        "Invalid tile ID",
    )
    count = len(eligible) if run["method"] == "autotune" else BUDGET[scale]
    reason = None
    if run["method"] != "autotune" and not any(r["us"] is not None for r in trials[:4]):
        count = 4
        reason = "invalid_start"
    elif not any(r["us"] is not None for r in trials):
        reason = "empty_grid"
    require(run.get("reason") == reason, "Wrong stopping reason")
    ids = {t["tile"] for t in trials}
    require(
        len(ids) == len(trials) == count and ids <= eligible,
        "Bad search budget or tile",
    )
    valid = [r for r in trials if r["us"] is not None]
    winner = min(valid, key=lambda r: r["us"])["tile"] if valid else None
    require(run["winner"] == winner, "Inconsistent selection")
    limit = fastest(times) * SLOWDOWN
    first = None
    last = builds = 0
    for i, r in enumerate(trials, 1):
        require(
            number(r["elapsed_ms"]) and last < r["elapsed_ms"] <= run["ms"],
            "Invalid clock",
        )
        verify(r, cold=run["mode"] == "cold", elapsed=r["elapsed_ms"] - last)
        last = r["elapsed_ms"]
        builds += r["builds"]
        if (
            first is None
            and r["us"] is not None
            and times.get(r["tile"], float("inf")) <= limit
        ):
            first = (i, builds, last)
    check_path(
        scale,
        run["method"],
        run["seed"],
        tuple((r["tile"], r["origin"], r["us"]) for r in trials),
    )
    us = times.get(winner) if winner is not None else None
    return dict(
        first=first,
        calls=len(trials),
        reason=reason,
        success=us is not None and us <= limit,
        us=us,
        builds=builds,
        failed=len(trials) - len(valid),
        ms=run["ms"],
        winner=winner,
    )


def summary(data, scale):
    expected = [
        dict(
            **asdict(t),
            excluded="shared_memory" if t.shared_bytes > SHARED_BYTES else None,
        )
        for t in grid(scale)
    ]
    require(
        data["grid"] == expected and tuple(data["shape"]) == SOURCES[scale],
        "Wrong grid or shape",
    )
    eligible = {i for i, t in enumerate(expected) if not t["excluded"]}
    times = references(data["checks"], eligible)
    runs = data["runs"]
    keys = set(product(("cold", "warm"), METHODS, SEEDS))
    require(
        len(runs) == len(keys)
        and {(r["mode"], r["method"], r["seed"]) for r in runs} == keys,
        "Incomplete runs",
    )
    require(len(data["preheat"]) == len(eligible), "Missing warmup")
    for row in data["preheat"]:
        verify(row, cold=True)
    table = {}
    for r in runs:
        table[r["mode"], r["method"], r["seed"]] = inspect_run(
            r, times, eligible, scale
        )
    return times, table


def spread(xs):
    return f"{median(xs):.2f} [{min(xs):.2f}, {max(xs):.2f}]" if xs else "—"


def render(folder):
    lines = [
        "# Matrix product tuning",
        "",
        "Times are medians [min, max] over five seeds. IDs index the zero-based",
        "grid in each log. Independent verification uses the median of five new",
        "operand draws per tile. The target is within 5% of the fastest verified",
        "tile. First hit lists median evaluations / builds / elapsed ms among hits.",
        "Hits are retrospective. Searches ran to budget. Selected counts returned",
        "winners reaching the target. An invalid winner counts as a miss.",
        "Builds and failures are totals over the five searches. Selection time",
        "includes setup, validation and search. Kernel time excludes those costs.",
        "",
    ]
    for scale in SOURCES:
        data = load_series(folder, "source", scale)
        times, table = summary(data, scale)
        best = min((i for i in times if i is not None), key=times.get, default=None)
        n = sum(not t["excluded"] for t in data["grid"])
        label = (
            "Measured grid minimum"
            if scale == "small" and len(times) == n + 1
            else "Best observed"
        )
        lines.extend(
            [
                f"## {scale.title()} · {n}/{len(data['grid'])} eligible",
                "",
                (
                    f"{label} {times[best]:.3f} µs (tile {best}), "
                    if best is not None
                    else "No valid tile, "
                )
                + f"torch.mm {times[None]:.3f} µs. "
                f"Verified {len(times) - 1}/{n} tiles.",
                "",
                "| Cache | Method | Calls/run | Builds | Failures | Hits | First hit | Selected | Winner IDs | Search ms | Kernel µs |",
                "|---|---|---:|---:|---:|---:|---|---:|---|---|---|",
            ]
        )
        for mode, method in product(("cold", "warm"), METHODS):
            rows = [table[mode, method, s] for s in SEEDS]
            hits = [r["first"] for r in rows if r["first"]]
            first = " / ".join(f"{median(x):.2f}" for x in zip(*hits)) or "—"
            cols = [
                mode,
                method,
                ", ".join(str(v) for v in sorted({r["calls"] for r in rows})),
                sum(r["builds"] for r in rows),
                sum(r["failed"] for r in rows),
                len(hits),
                first,
                sum(r["success"] for r in rows),
                ", ".join(str(r["winner"]) for r in rows),
                spread([r["ms"] for r in rows]),
                spread([r["us"] for r in rows if r["us"] is not None]),
            ]
            lines.append("| " + " | ".join(map(str, cols)) + " |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    (folder / "tuning.md").write_text(render(folder), encoding="utf-8")
