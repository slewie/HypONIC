"""Diagnostic only. Measure launch intervals and device activities in separate passes."""

import argparse
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

from .profile import Stages, operators, run
from .protocol import SEEDS, SIZES
from .provenance import load_series, store_series


def collect():
    import torch
    from torch.profiler import ProfilerActivity, profile

    rows = []
    for size in SIZES:
        ops = operators("compiled", "sphere")
        run(torch, size, 777, ops, None)
        for seed in SEEDS:
            stage = Stages(torch)
            row = dict(size=size, seed=seed)
            results = []
            for enabled in (False, True) if seed % 2 == 0 else (True, False):
                torch.cuda.synchronize()
                start = perf_counter()
                results.append(
                    run(
                        torch,
                        size,
                        seed,
                        ops,
                        None,
                        profile=stage.mark if enabled else None,
                    )
                )
                torch.cuda.synchronize()
                row["marked" if enabled else "bare"] = (perf_counter() - start) * 1000
            totals = stage.totals()
            row["interval"] = totals["records"]
            row["share"] = totals["records"] / sum(totals.values())
            submission = []

            def dispatch(*args):
                start = perf_counter()
                result = ops[1](*args)
                submission.append((perf_counter() - start) * 1000)
                return result

            results.append(run(torch, size, seed, (ops[0], dispatch, ops[2]), None))
            row["submit"] = sum(submission)
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as prof:
                results.append(run(torch, size, seed, ops, None))
                torch.cuda.synchronize()
            # Count device activities once, excluding nested CPU attribution.
            events = [e for e in prof.events() if e.device_type.name == "CUDA"]
            if not events:
                raise RuntimeError("CUDA activity tracing unavailable")
            row["events"] = len(events)
            row["activity"] = sum(e.time_range.elapsed_us() for e in events) / 1000
            if len({r.score for r in results}) != 1:
                raise ValueError("Score changed across profiling passes")
            rows.append(row)
    return rows


def render(folder):
    rows = load_series(folder, "activity")
    keys = {(tuple(r["size"]), r["seed"]) for r in rows}
    if keys != {(size, s) for size in SIZES for s in SEEDS} or len(keys) != len(rows):
        raise ValueError("Incomplete activity trace")
    lines = [
        "# Compiled Sphere timing diagnostics",
        "",
        "Medians in ms across five seeds. Bare and marked include host result delivery.",
        "The records interval uses CUDA events and includes launch gaps. Submission",
        "is host time inside the records call, including dispatch and possible waits.",
        "Activity sums all CUDA activities across the entire search once per device",
        "event in a separate profiler run. Passes use identical draws and verify",
        "the same score. Different passes overlap work differently. Their durations",
        "cannot be subtracted to isolate overhead or predict a fusion speedup.",
        "",
        "| P × D | Bare | Marked | Records interval | Marked share | Records submission | All CUDA activity |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p, d in SIZES:
        samples = [r for r in rows if tuple(r["size"]) == (p, d)]
        values = []
        for key in ("bare", "marked", "interval", "share", "submit", "activity"):
            if not all(
                r["events"] > 0 and isfinite(r[key]) and r[key] > 0 and r["share"] <= 1
                for r in samples
            ):
                raise ValueError("Invalid activity trace")
            x = median(r[key] for r in samples)
            values.append(f"{x:.1%}" if key == "share" else f"{x:.3f}")
        lines.append(f"| {p} × {d} | " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        store_series(args.directory, "activity", collect())
    (args.directory / "activity.md").write_text(
        render(args.directory), encoding="utf-8"
    )
