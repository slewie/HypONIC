"""Build the short-workload report from observations, without a model."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import median

from . import environment
from . import experiment as exp
from .links import link
from .measure import control_summary
from .protocol import feasibility, positive, validate_cost

ROOT = Path(__file__).parent
INFEASIBLE = {"pp_floor", "ram_limit", "vram_limit"}
ERRORS = {"oom", "timeout", "crash", "parse_error", "unknown_memory"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for lineno, row in enumerate(rows, 2):
        for key, value in row.items():
            if key in ("seed", "index", "point"):
                row[key] = int(value)
            elif key not in ("phase", "method", "status"):
                row[key] = float(value) if value else None
        if any(isinstance(v, float) and not math.isfinite(v) for v in row.values()):
            raise ValueError(f"{path}:{lineno}: Nonfinite observation")
        if not -1 <= row["point"] < len(exp.GRID):
            raise ValueError("Invalid candidate or cost")
        if row["status"] in INFEASIBLE | {"ok", "unknown_memory"}:
            if not row["pp"] or not row["tg"] or row["pp"] < 0 or row["tg"] < 0:
                raise ValueError("Invalid throughput")
            if feasibility(row["pp"], row["ram"], row["vram"]) != row["status"]:
                raise ValueError("Inconsistent eligibility")
        if row["status"] not in INFEASIBLE | ERRORS | {"ok"}:
            raise ValueError(f"Unknown status {row['status']}")
        validate_cost(row, f"{path}:{lineno}")
    return rows


def campaigns(rows):
    if any(r["phase"] not in {"control", "search", "confirm"} for r in rows):
        raise ValueError("Unexpected workload")
    controls = [r for r in rows if r["phase"] == "control"]
    expected = (
        len(exp.SEEDS) * len(exp.METHODS) * exp.BUDGETS[-1] // (3 * exp.BATCH) + 1
    )
    if [r["index"] for r in controls] != list(range(expected)) or any(
        r["point"] != -1 for r in controls
    ):
        raise ValueError("Incomplete default controls")
    for row in rows:
        if row["phase"] == "search" and (
            row["method"] not in exp.METHODS
            or row["seed"] not in exp.SEEDS
            or row["point"] == -1
            or not positive(row.get("elapsed_s"))
        ):
            raise ValueError("Invalid search trajectory")
    for traj in exp.groups(rows).values():
        if [r["index"] for r in traj] != list(range(1, exp.BUDGETS[-1] + 1)):
            raise ValueError("Incomplete trajectory")
        previous = 0.0
        for row in traj:
            label = f"short.csv {row['method']} seed {row['seed']} call {row['index']}"
            validate_cost(row, label)
            elapsed = row["elapsed_s"]
            if elapsed <= previous or elapsed - previous + 1e-9 < row["cost_s"]:
                raise ValueError(f"{label}: search clock misses attempt cost")
            previous = elapsed
    return list(exp.checkpoints(rows))


def summarize(rows):
    if sorted(r["seed"] for r in rows) != list(range(exp.RECHECKS)):
        raise ValueError("Incomplete repeat panel")
    out = dict(
        ok=all(r["status"] == "ok" for r in rows), cost=sum(r["cost_s"] for r in rows)
    )
    for key in ("pp", "tg", "ram", "vram"):
        values = [r[key] for r in rows]
        if None not in values:
            out[key] = median(values) if key in ("pp", "tg") else max(values)
            out[key + "_low"] = min(values)
            out[key + "_high"] = max(values)
    return out


def panels(rows, phase, points):
    checks = [row for row in rows if row["phase"] == phase]
    if set(r["point"] for r in checks) != points:
        raise ValueError(f"Unexpected {phase} candidates")
    return {
        p: summarize([r for r in checks if r["point"] == p]) for p in sorted(points)
    }


def shown(value):
    return "—" if value is None else f"{value:.2f}"


def span(stats, key):
    if key not in stats:
        return "—"
    return f"{stats[key]:.1f} [{stats[key + '_low']:.1f}, {stats[key + '_high']:.1f}]"


def delta(candidate, baseline, key="tg"):
    if not candidate["ok"] or not baseline["ok"]:
        return "—"
    return f"{100 * (candidate[key] / baseline[key] - 1):+.2f}%"


def hits(run, target):
    return next(
        (r["elapsed_s"] for r in run if r["status"] == "ok" and r["tg"] >= target), None
    )


def selection(rows):
    cases = campaigns(rows)
    points = {best["point"] for *_, best in cases if best}
    checks = panels(rows, "confirm", points | set(exp.SMALL) | {-1})
    return cases, checks


def report(rows, machine=None, *, directory=ROOT):
    cases, checks = selection(rows)
    controls = [r for r in rows if r["phase"] == "control"]
    noise = control_summary(controls)
    grid = [checks[p]["tg"] for p in exp.SMALL if checks[p]["ok"]]
    target = 0.95 * max(grid) if grid else None
    horizon = min(traj[-1]["elapsed_s"] for traj in exp.groups(rows).values())
    lines = [
        "# Short workload results",
        "",
        environment.caption(machine or environment.machine()),
        "",
        " · ".join(
            [
                link(directory, "Protocol and reproduction", ROOT / "README.md"),
                link(directory, "Per-process observations", directory / "short.csv"),
            ]
        ),
        "",
        f"PP256 and TG64, separate tests. The common search horizon is {horizon:.3f} s.",
        f"Default controls ({len(controls)}) have TG {shown(noise.get('tg'))} [{shown(noise.get('low'))}, {shown(noise.get('high'))}] tokens/s.",
        "**Instability flag raised.** Treat small rankings as inconclusive."
        if noise["unstable"]
        else "Controls passed the prespecified stability check.",
        "",
        "## Search trajectories",
        "",
        "Times in seconds include failed attempts. First hit uses the observed trial, before confirmation.",
        "Ineligible counts completed measurements outside the limits. Errors count process, parser or telemetry failures.",
        f"The retrospective target is {shown(target)} tokens/s, 95% of the fastest eligible grid median."
        if grid
        else "No grid setting qualified. The target is undefined.",
        "A dash indicates no qualifying observation. Only the maximum budget contributes to these counts.",
        "",
        "| Method | Seed | Calls | Distinct | Ineligible | Errors | Error cost (s) | First feasible (s) | First hit (s) | Total (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (method, seed), run in exp.groups(rows).items():
        failures = [r for r in run if r["status"] in ERRORS]
        misses = sum(r["status"] in INFEASIBLE for r in run)
        hit = hits(run, target) if target is not None else None
        lines.append(
            f"| {method} | {seed} | {len(run)} | {len(set(r['point'] for r in run))} | {misses} | {len(failures)}/{len(run)} | {sum(r['cost_s'] for r in failures):.2f} | {shown(hits(run, 0))} | {shown(hit)} | {run[-1]['elapsed_s']:.2f} |"
        )
    lines += [
        "",
        "## Selection by budget",
        "",
        "Each row takes the best feasible search TG so far. The last columns use fresh processes.",
        "The same candidate ID shares a confirmation panel across methods and budgets.",
        "A failed confirmation has no confirmed gain. The time row stops at the common horizon.",
        "",
        "| Method | Seed | Budget | Calls | ID | Search TG | Confirmed PP | Confirmed TG | TG vs default |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, seed, label, run, best in cases:
        row = f"| {method} | {seed} | {label} | {len(run)} |"
        if best is None:
            lines.append(row + " — | — | — | — | — |")
            continue
        p = best["point"]
        stats = checks[p]
        rates = f"{stats['pp']:.1f} | {stats['tg']:.1f}" if stats["ok"] else "— | —"
        lines.append(
            row + f" {p} | {best['tg']:.1f} | {rates} | {delta(stats, checks[-1])} |"
        )
    lines += [
        "",
        "## Independent confirmation and reduced grid",
        "",
        "Median [min, max] of three process medians in tokens/s. Memory is the maximum observed MiB.",
        "All three runs must pass. G marks the eight exhaustively evaluated reference settings.",
        "Knobs are threads / batch / microbatch / GPU layers / Flash Attention.",
        "",
        "| ID | Knobs | PP | TG | RAM | VRAM | Eligible | TG vs default |",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for p, s in checks.items():
        knobs = "default"
        if p != -1:
            c = exp.GRID[p]
            knobs = f"{c.threads}/{c.batch}/{c.ubatch}/{c.layers}/{c.flash}"
        tag = " G" if p in exp.SMALL else ""
        lines.append(
            f"| {p}{tag} | {knobs} | {span(s, 'pp')} | {span(s, 'tg')} | {shown(s.get('ram'))} | {shown(s.get('vram'))} | {'yes' if s['ok'] else 'no'} | {delta(s, checks[-1])} |"
        )
    lines += [
        "",
        "## Cost accounting",
        "",
        "| Phase | Status | Attempts | Attempt seconds |",
        "|---|---|---:|---:|",
    ]
    for (phase, status), n in sorted(
        Counter((r["phase"], r["status"]) for r in rows).items()
    ):
        cost = sum(
            r["cost_s"] for r in rows if (r["phase"], r["status"]) == (phase, status)
        )
        lines.append(f"| {phase} | {status} | {n} | {cost:.2f} |")
    valid = [r for r in rows if r["steady_s"] is not None]
    if valid:
        lines += [
            "",
            "Median seconds per parsed process including ineligible attempts, in phase order.",
            "",
        ]
        for key in ("setup_s", "warmup_s", "steady_s", "wall_s"):
            lines.append(f"- {key} {median(r[key] for r in valid):.3f}")
    return "\n".join(lines) + "\n"


def verify_trajectories(rows):
    """Check that the recorded feedback actually yields each logged proposal."""
    campaigns(rows)
    for (method, seed), run in exp.groups(rows).items():
        study = exp.Search(method, seed)
        for start in range(0, len(run), exp.BATCH):
            batch = run[start : start + exp.BATCH]
            if study.ask() != [r["point"] for r in batch]:
                raise ValueError(
                    f"Trajectory mismatch: {method} seed {seed} batch at {start}"
                )
            study.tell(batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    folder = args.directory
    rows = read_csv(folder / "short.csv")
    if args.verify:
        verify_trajectories(rows)
    (folder / "results.md").write_text(
        report(rows, environment.machine(folder), directory=folder),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
