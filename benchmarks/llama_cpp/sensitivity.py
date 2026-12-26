"""Post-hoc sensitivity of the 20-call comparison on fixed measurements."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import optuna

from . import compare_grid as cmp
from . import environment, grid, measure, report

CALLS = 20
MATCHED = "tpe5-common"


def by_method(plan, task):
    return {
        m: [r for r in plan["rows"] if r["task"] == task and r["method"] == m]
        for m in cmp.METHODS
    }


def generate(data, plan):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    results = {}
    for task in grid.TASKS:
        rows = by_method(plan, task)
        first, second = [grid.table(data, task, k)[0] for k in (0, 1)]
        reverse = {m: [] for m in cmp.METHODS}
        common = []
        for seed in cmp.SEEDS:
            start = rows["ga"][seed]["order"][:5]
            if any(rows[m][seed]["order"][:5] != start for m in ("pso", "iwpso")):
                raise ValueError("Population starts differ")
            order = cmp.trace(task, first, "tpe5", seed, start=start, limit=CALLS)
            common.append(cmp.best(order, first))
            for method in cmp.METHODS:
                order = cmp.trace(task, second, method, seed, limit=CALLS)
                reverse[method].append(cmp.best(order, second))
        results[task] = {MATCHED: common, "reverse": reverse}
    first = grid.table(data, "short", 0, expanded=True)[0]
    expanded = {
        m: [
            cmp.best(
                cmp.trace("short", first, m, seed, limit=CALLS, expanded=True), first
            )
            for seed in cmp.SEEDS
        ]
        for m in cmp.METHODS
    }
    return dict(
        source=cmp.digest([data, plan]), calls=CALLS, picks=results, expanded=expanded
    )


def scores(picks, table):
    ref = grid.winner(table)
    if len(picks) != len(cmp.SEEDS) or any(
        p is not None and p not in table for p in picks
    ):
        raise ValueError("Invalid sensitivity picks")
    return np.array(
        [
            cmp.gap_percent(table[p], table[ref])
            if table.get(p) is not None
            else np.nan
            for p in picks
        ]
    )


def interval(a, b):
    """Resample whole seed pairs, conditional on both choices being feasible."""
    diff = a - b
    diff = diff[np.isfinite(diff)]
    if not len(diff):
        return "0 | —"
    rng = np.random.default_rng(202612)
    means = rng.choice(diff, (20000, len(diff))).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return f"{len(diff)} | {diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def summary(a):
    eligible = a[np.isfinite(a)]
    gap = report.shown(eligible.mean() if len(eligible) else None)
    return f"{len(eligible)} | {np.count_nonzero(eligible <= 5)} | {gap}"


def short_comparison(data, plan, expanded):
    rows = by_method(plan, "short")
    lines = [
        "## Short grid size",
        "",
        "Both searches use 20 calls per start. Each scores against its own second-pass minimum. "
        "The 48-point search adds 256/64 and 320/256 effective batch pairs. "
        "This changes the pair index encoding as well as the reference. Both grids reuse the same two passes.",
        "",
        "| Points | First minimum ID (ms) | Second minimum ID (ms) |",
        "|---:|---:|---:|",
    ]
    tables = []
    for full in (False, True):
        pair = [grid.table(data, "short", k, expanded=full)[0] for k in (0, 1)]
        tables.append(pair[1])
        minima = [f"{grid.winner(t)} ({t[grid.winner(t)]:.2f})" for t in pair]
        lines.append(f"| {len(pair[0])} | {minima[0]} | {minima[1]} |")
    lines += [
        "",
        "| Method | 32 eligible | Within 5% | Gap % | 48 eligible | Within 5% | Gap % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in cmp.METHODS:
        picks = [r["picks"][cmp.budgets("short").index(CALLS)] for r in rows[m]]
        small = summary(scores(picks, tables[0]))
        large = summary(scores(expanded[m], tables[1]))
        lines.append(f"| {m} | {small} | {large} |")
    return lines


def render(data, plan, checks, extra):
    if extra["source"] != cmp.digest([data, plan]) or extra["calls"] != CALLS:
        raise ValueError("Unrelated sensitivity run")
    cmp.confirmed(data, plan, checks)
    lines = [
        "# Sensitivity at 20 calls",
        "",
        environment.caption(data["machine"]),
        "",
        f"Exploratory analysis on the same two measured passes, {len(cmp.SEEDS)} starts per row. "
        "Hit counts include every start. Gaps are mean percentages above the lowest eligible time on the scoring pass, among eligible picks.",
        "The reverse run trains on pass two and scores on pass one. It reuses the same measurements.",
        "TPE-1 gets immediate feedback. Other adaptive methods get batches of five. "
        "TPE-5 common starts with the exact five proposals of GA, PSO and IWPSO, including duplicates. All five count.",
        "",
        "| Task | Method | Eligible | Within 5% | Gap % | Reverse eligible | Reverse within 5% | Reverse gap % |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    counts = []
    paired = []
    fresh = []
    for task in grid.TASKS:
        rows = by_method(plan, task)
        first, second = [grid.table(data, task, k)[0] for k in (0, 1)]
        obs = extra["picks"][task]
        forward = {m: [r["picks"][1] for r in runs] for m, runs in rows.items()}
        forward[MATCHED] = obs[MATCHED]
        scores_by_method = {}
        for m, picks in forward.items():
            a = scores(picks, second)
            scores_by_method[m] = a
            reverse = (
                "— | — | —"
                if m == MATCHED
                else summary(scores(obs["reverse"][m], first))
            )
            lines.append(f"| {task} | {m} | {summary(a)} | {reverse} |")
            freq = Counter(picks)
            labels = ", ".join(
                f"{p if p is not None else 'none'} × {n}" for p, n in freq.most_common()
            )
            counts.append(f"| {task} | {m} | {len(set(freq) - {None})} | {labels} |")
        for m in ("ga", "pso", "iwpso"):
            paired.append(
                f"| {task} | {m} | {interval(scores_by_method[m], scores_by_method[MATCHED])} |"
            )
        for p in sorted(cmp.selected(plan) | {-1}):
            if p not in second and p != -1:
                continue
            reps = [r for r in checks["rows"] if r["point"] == p]
            eligible = task != "limited" or max(r["vram"] for r in reps) <= grid.CAP
            times = [r["ms"][int(task != "short")] for r in reps]
            span = (
                f"{median(times):.2f} [{min(times):.2f}, {max(times):.2f}]"
                if eligible
                else "—"
            )
            prior = grid.table(data, task, 1)[1] if p == -1 else second[p]
            n = sum(ids.count(p) for m, ids in forward.items() if m != MATCHED)
            fresh.append(f"| {task} | {p} | {n} | {report.shown(prior)} | {span} |")
    lines += [
        "",
        "## Common starts",
        "",
        "Difference in gap, method minus TPE-5 common, in percentage points on pass two. Positive values favor TPE. "
        "Intervals are descriptive 95% percentile intervals over 20,000 paired resamples of jointly eligible starts (seed 202612). "
        "They exclude variation from collecting new tables and are unadjusted for multiple comparisons.",
        "",
        "| Task | Method | Pairs | Mean difference [interval] |",
        "|---|---|---:|---:|",
        *paired,
        "",
        *short_comparison(data, plan, extra["expanded"]),
        "",
        "## Selection frequencies",
        "",
        "Multiple searches choosing the same ID share one scoring observation. Counts cover the forward run only.",
        "",
        "| Task | Method | Distinct IDs | ID × starts |",
        "|---|---|---:|---|",
        *counts,
        "",
        "## Measurement variation",
        "",
        "Only the union of the original seed-0 picks and default (−1) was checked live. "
        "Uses count selections across all starts of the original six methods. "
        "Fresh numbers are median [min, max] of three process medians. A dash indicates a failed cap. "
        "The default on pass two uses nine controls. These checks do not replace any scoring observations.",
        "",
        "| Task | ID | Uses | Pass two ms | Fresh ms |",
        "|---|---:|---:|---:|",
        *fresh,
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("search", "replay", "verify"))
    parser.add_argument("--source", type=Path, default=report.ROOT)
    parser.add_argument("--out", type=Path, default=report.ROOT)
    args = parser.parse_args()
    data, plan = cmp.load(args.source)
    checks = json.loads((args.out / "checks.json").read_text(encoding="utf-8"))
    path = args.out / "sensitivity.json"
    if args.mode == "search":
        cmp.confirmed(data, plan, checks)
        measure.save(path, generate(data, plan))
    extra = json.loads(path.read_text(encoding="utf-8"))
    if args.mode == "verify":
        cmp.confirmed(data, plan, checks)
        if generate(data, plan) != extra:
            raise ValueError("Sensitivity picks differ from regenerated choices")
        print("Verified reverse, shared-start and expanded-grid selections")
        return
    (args.out / "sensitivity.md").write_text(
        render(data, plan, checks, extra), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
