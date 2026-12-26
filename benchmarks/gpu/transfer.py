"""Freeze source winners, measure carry-over, then independently retune."""

import argparse
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

from .analysis import inspect_run, references, require, summary
from .protocol import HOLDOUT, METHODS, SEEDS, grid


def break_even(setup_ms, baseline_us, selected_us):
    if (
        not all(isfinite(x) for x in (setup_ms, baseline_us, selected_us))
        or min(baseline_us, selected_us) <= 0
    ):
        raise ValueError("Invalid times")
    if baseline_us <= selected_us:
        return None
    return ceil(max(setup_ms, 0) * 1000 / (baseline_us - selected_us))


def frozen(folder, scale):
    data = json.loads((folder / f"{scale}.json").read_text(encoding="utf-8"))
    times, table = summary(data, scale)
    ids = sorted({r["winner"] for r in table.values() if r["winner"] is not None})
    eligible = {i for i, t in enumerate(data["grid"]) if t["excluded"] is None}
    return times, table, ids, eligible


def transfer(folder, scale):
    from .kernel import Product, inputs, isolated_kernel
    from .tune import check_grid, ms, tune

    _, _, ids, _ = frozen(folder, scale)
    shape = HOLDOUT[scale]
    op = Product(*inputs(shape, 42))
    tiles = grid(scale)
    carried = []
    for i in ids:
        with isolated_kernel() as fresh:
            start = perf_counter()
            measurement = op.evaluate(fresh, tiles[i])
            carried.append(dict(tile=i, ms=ms(start), **measurement))
    with isolated_kernel() as fresh:
        retuned = tune(op, fresh, scale, "autotune", 0, "cold")
        checks = check_grid(shape, scale, fresh)
    return dict(shape=shape, carried=carried, retuned=retuned, checks=checks)


def payback(values):
    finite = [v for v in values if v is not None]
    return f"{median(finite):,.0f} ({len(finite)}/{len(values)})" if finite else "never"


def render(folder):
    from .analysis import verify

    lines = [
        "# Frozen settings and break-even",
        "",
        "Freeze both sets of winners before opening the holdout. Cold source",
        "runs represent deployments that pay for compilation. Kernel times",
        "are independent medians in µs. A single fresh exhaustive search on",
        "each holdout supplies the retuned configuration, shared across rows.",
        "This comparison gives no estimate of retuning variance.",
        "",
        "For each seed compute calls to amortize setup from device time saved.",
        "Report the median finite count (finite cases / all seeds). Never",
        "means no positive saving. Assume an already available torch.mm.",
        "Source cost includes the full cold search. Transfer treats that cost",
        "as sunk and pays for one cold evaluation including validation.",
        "Retuning pays the difference between exhaustive and transfer setup.",
        "The comparison assumes repeated graph replay with resident inputs.",
        "It excludes separate verification and application integration.",
        "",
    ]
    for scale, shape in HOLDOUT.items():
        source, table, ids, eligible = frozen(folder, scale)
        log = json.loads(
            (folder / f"transfer-{scale}.json").read_text(encoding="utf-8")
        )
        require(
            tuple(log["shape"]) == shape and [r["tile"] for r in log["carried"]] == ids,
            "Wrong transfer cohort",
        )
        costs = {}
        for row in log["carried"]:
            verify(row)
            require(
                row["us"] is not None and 0 < row["ms"] < float("inf"),
                "Invalid transferred tile",
            )
            costs[row["tile"]] = row["ms"]
        times = references(log["checks"], eligible)
        require(
            log["retuned"]["method"] == "autotune" and log["retuned"]["mode"] == "cold",
            "Wrong baseline",
        )
        baseline = inspect_run(log["retuned"], times, eligible, scale)
        require(
            baseline["us"] is not None and all(i in times for i in ids),
            "Failed verification",
        )
        lines.extend(
            [
                f"## {scale.title()} · {shape}",
                "",
                f"Holdout torch.mm {times[None]:.3f} µs. Exhaustive winner {baseline['winner']} "
                f"took {baseline['us']:.3f} µs after {baseline['ms']:.1f} ms of search. "
                f"All {len(ids)} unique source winners passed the holdout checks.",
                "",
                "| Source | Source vs torch calls | Transfer µs | Setup ms | Transfer vs torch calls | Retune vs transfer calls |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for method in METHODS:
            rows = [table["cold", method, s] for s in SEEDS]
            require(all(r["us"] is not None for r in rows), "Missing source winner")
            wins = [r["winner"] for r in rows]
            src = [break_even(r["ms"], source[None], r["us"]) for r in rows]
            carry = [break_even(costs[i], times[None], times[i]) for i in wins]
            retune = [
                break_even(baseline["ms"] - costs[i], times[i], baseline["us"])
                for i in wins
            ]
            lines.append(
                f"| {method} | {payback(src)} | {median(times[i] for i in wins):.3f} | "
                f"{median(costs[i] for i in wins):.2f} | {payback(carry)} | {payback(retune)} |"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        from .tune import save

        for scale in HOLDOUT:
            save(
                args.directory / f"transfer-{scale}.json",
                transfer(args.directory, scale),
            )
    (args.directory / "transfer.md").write_text(
        render(args.directory), encoding="utf-8"
    )
