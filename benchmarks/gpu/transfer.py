"""Freeze source winners, measure carry-over, then independently retune."""

import argparse
from math import ceil, isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

from .analysis import inspect_run, references, summary
from .protocol import HOLDOUT, METHODS, SEEDS, grid
from .provenance import frozen_selection, load_series, store_series
from .validation import check_device, check_monitor, require, verify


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
    data = load_series(folder, "source", scale)
    times, table = summary(data, scale)
    ids = sorted({r["winner"] for r in table.values() if r["winner"] is not None})
    eligible = {i for i, t in enumerate(data["grid"]) if t["excluded"] is None}
    return times, table, ids, eligible


def transfer(folder, scale):
    from .kernel import Product, inputs, isolated_kernel
    from .monitor import device_state, observe
    from .tune import check_grid, ms, tune

    _, _, ids, _ = frozen(folder, scale)
    frozen_selection(folder, scale, create_new=True)
    shape = HOLDOUT[scale]
    op = Product(*inputs(shape, 42))
    tiles = grid(scale)
    carried = []
    for i in ids:
        with isolated_kernel() as fresh:
            state = device_state()
            start = perf_counter()
            measurement = op.evaluate(fresh, tiles[i])
            measurement["device"] = state
            observe(op, measurement, 1, 1)
            carried.append(dict(tile=i, ms=ms(start), **measurement))
    with isolated_kernel() as fresh:
        retuned = tune(op, fresh, scale, "autotune", 0, "cold")
        checks = check_grid(shape, scale, fresh)
    return dict(shape=shape, carried=carried, retuned=retuned, checks=checks)


def payback(values, expected=None):
    if expected is not None and len(values) < expected:
        return f"unavailable ({len(values)}/{expected} valid)"
    finite = [v for v in values if v is not None]
    return f"{median(finite):,.0f} ({len(finite)}/{len(values)})" if finite else "never"


def verified_transfer(folder, scale, ids, eligible):
    shape = HOLDOUT[scale]
    log = load_series(folder, "transfer", scale)
    require(
        tuple(log["shape"]) == shape and [r["tile"] for r in log["carried"]] == ids,
        "Wrong transfer cohort",
    )
    costs = {}
    for row in log["carried"]:
        if "device" in row:
            check_device(row["device"])
            check_monitor([row], required=True)
        verify(row, cold=True, elapsed=row["ms"])
        require(
            0 < row["ms"] < float("inf"),
            "Invalid transferred tile",
        )
        if row["us"] is not None:
            costs[row["tile"]] = row["ms"]
    times = references(log["checks"], eligible)
    require(
        log["retuned"]["method"] == "autotune" and log["retuned"]["mode"] == "cold",
        "Wrong baseline",
    )
    baseline = inspect_run(log["retuned"], times, eligible, scale)
    return times, costs, baseline, log["checks"]


def render(folder):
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
        times, costs, baseline, checks = verified_transfer(folder, scale, ids, eligible)
        valid = set(costs) & set(times)
        outcome = (
            f"Exhaustive winner {baseline['winner']} took {baseline['us']:.3f} µs"
            if baseline["us"] is not None
            else "No verified exhaustive winner"
        )
        status = (
            f"All {len(ids)} unique source winners passed the holdout checks."
            if ids and len(valid) == len(ids)
            else f"{len(valid)}/{len(ids)} transferred tiles verified. Missing comparisons are unavailable."
        )
        lines.extend(
            [
                f"## {scale.title()} · {shape}",
                "",
                f"Holdout torch.mm {times[None]:.3f} µs. {outcome} after {baseline['ms']:.1f} ms of search. {status}",
                "",
                "| Source | Source vs torch calls | Transfer µs | Setup ms | Transfer vs torch calls | Retune vs transfer calls |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for method in METHODS:
            rows = [table["cold", method, s] for s in SEEDS]
            wins = [r["winner"] for r in rows if r["winner"] in valid]
            src = [
                break_even(r["ms"], source[None], r["us"])
                for r in rows
                if r["us"] is not None
            ]
            carry = [break_even(costs[i], times[None], times[i]) for i in wins]
            retune = (
                []
                if baseline["us"] is None
                else [
                    break_even(baseline["ms"] - costs[i], times[i], baseline["us"])
                    for i in wins
                ]
            )
            latency = f"{median(times[i] for i in wins):.3f}" if wins else "—"
            setup = f"{median(costs[i] for i in wins):.2f}" if wins else "—"
            lines.append(
                f"| {method} | {payback(src, len(SEEDS))} | {latency} | "
                f"{setup} | {payback(carry, len(SEEDS))} | {payback(retune, len(SEEDS))} |"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        for scale in HOLDOUT:
            store_series(
                args.directory, "transfer", transfer(args.directory, scale), scale
            )
    (args.directory / "transfer.md").write_text(
        render(args.directory), encoding="utf-8"
    )
