"""Evaluate default-first sampling, repeated finalists and a grouped grid slice."""

import argparse
import json
import random
import re
from pathlib import Path
from statistics import mean, median

from . import compare_grid as compare
from . import environment, grid, joint, measure, protocol, report, runner
from .links import link

DEFAULT = 63
CALLS = 20
SLICE = tuple(range(3, 64, 8))


def unique(row):
    """Reuse a fixed table. Never tell an optimizer a score for a different point."""
    order = list(dict.fromkeys([DEFAULT, *row["order"][: CALLS - 1]]))
    remaining = sorted(set(grid.ids(row["task"])) - set(order))
    random.Random(890 + row["seed"]).shuffle(remaining)
    return (order + remaining)[:CALLS]


def pooled(plan, task):
    return {
        p
        for row in plan["rows"]
        if row["task"] == task and row["seed"] == 0
        for p in unique(row)
    }


def shortlist(data, plan):
    result = {}
    for task in grid.TASKS:
        train, _ = grid.table(data, task, 0)
        pool = pooled(plan, task)
        valid = [p for p in sorted(pool) if p != DEFAULT and train[p] is not None]
        result[task] = sorted(valid, key=train.get)[:2]
    return result


def group(session, k):
    threads = session.manifest["machine"]["threads"]
    configs = grid.settings(threads)
    profiles = grid.PROFILES if k == 1 else grid.PROFILES[::-1]
    options = [
        "--threads",
        f"{configs[0].threads},{threads}",
        "--n-gpu-layers",
        "24,25",
        "--flash-attn",
        "off,on",
        "--batch-size",
        "256",
        "--ubatch-size",
        "256",
    ]
    cmd = joint.job(session, profiles, options)

    def parse(meta, text, log, ram, vram):
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        if len(rows) != 2 * len(SLICE):
            raise ValueError("Incomplete grouped run")
        segments = re.split(
            r"^llama-bench: benchmark [0-9]+/16: starting", log, flags=re.M
        )[1:]
        if len(segments) != len(rows):
            raise ValueError("Missing grouped progress log")
        offload = ""
        points = {}
        for i in range(0, len(rows), 2):
            pair = rows[i : i + 2]
            first = pair[0]
            key = grid.Candidate(
                first["n_threads"],
                first["n_batch"],
                first["n_ubatch"],
                first["n_gpu_layers"],
                {1: "on", 0: "off"}[first["flash_attn"]],
            )
            p = configs.index(key)
            if p not in SLICE or str(p) in points:
                raise ValueError("Repeated or unexpected grouped point")
            # llama-bench may reuse the loaded model between rows.
            segment = "".join(segments[i : i + 2])
            loads = re.findall(r"^load_tensors: offloaded .+$", segment, re.M)
            if loads:
                offload = loads[-1]
            protocol.verify_config(
                pair,
                offload + "\n" + segment,
                [p.prompt + p.generation for p in profiles],
                key,
                session.manifest["machine"],
            )
            values = joint.durations(pair, profiles)
            points[str(p)] = values if k == 1 else values[::-1]
        return dict(status=protocol.memory_status(ram, vram), points=points)

    result = session.attempt(
        f"group-{k}", dict(options=options, order=k), cmd, parse, timeout=60
    )
    if result["status"] != "ok":
        raise RuntimeError(f"Grouped process failed: {result['status']}")
    return {f: result[f] for f in ("points", "wall_s", "ram", "vram")}


def spec(data, plan):
    return dict(
        name="budget-v1",
        plan=compare.digest(plan),
        grid=compare.digest(data),
        calls=CALLS,
        seed=67,
        shortlist=shortlist(data, plan),
    )


def collect(args, data, plan):
    design = spec(data, plan)
    with measure.device() as used:
        session = measure.Session(args, used, design)
        if session.manifest["machine"] != data["machine"]:
            raise ValueError("Measurement host changed")
        points = set().union(*design["shortlist"].values())
        rows = compare.confirm(session, points, "leaders", design["seed"])
        grouped = [group(session, k) for k in (0, 1)]
        measure.save(
            args.out / "budget.json", dict(spec=design, rows=rows, grouped=grouped)
        )


def accounting(data, plan, checks):
    """Count one physical process once, even when both workloads use it."""
    first = {
        r["point"]: r["cost_s"]
        for r in data["rows"]
        if r["repeat"] == 0 and r["point"] != -1
    }
    fresh = checks["rows"]
    shared = set()
    lines = [
        "## Cost of pooled selection",
        "",
        "Each task pools six post-processed seed-0 lists. This selection uses more observations than a single 20-call search.",
        "The first pass already measured every point. The subset column sums recorded attempt seconds for the IDs used. "
        "It is an allocation of existing measurements, not a timed run of an adaptive optimizer.",
        "",
        "| Task | List slots | Distinct IDs | Domain | Subset s | Fresh processes | Fresh s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    slots = CALLS * len(compare.METHODS)
    for task in grid.TASKS:
        ids = pooled(plan, task)
        shared.update(ids)
        points = {-1, *checks["spec"]["shortlist"][task]}
        repeats = [r for r in fresh if r["point"] in points]
        lines.append(
            f"| {task} | {slots} | {len(ids)} | {len(grid.ids(task))} | "
            f"{sum(first[p] for p in sorted(ids)):.2f} | {len(repeats)} | {sum(r['cost_s'] for r in repeats):.2f} |"
        )
    cost = sum(r["cost_s"] for r in fresh)
    subset = sum(first[p] for p in sorted(shared))
    lines += [
        f"| Union | {slots * len(grid.TASKS)} | {len(shared)} | {len(first)} | {subset:.2f} | {len(fresh)} | {cost:.2f} |",
        "",
        "The union counts shared IDs and repeated measurements once per physical process. Do not add task rows.",
        "",
        "| Recorded phase | Processes | Attempt s |",
        "|---|---:|---:|",
    ]
    for k, label in enumerate(("Search table", "Scoring table")):
        rows = [r for r in data["rows"] if r["repeat"] == k]
        lines.append(
            f"| {label} including controls | {len(rows)} | {sum(r['cost_s'] for r in rows):.2f} |"
        )
    lines += [
        f"| Fresh pooled checks | {len(fresh)} | {cost:.2f} |",
        f"| Total | {len(data['rows']) + len(fresh)} | {sum(r['cost_s'] for r in data['rows']) + cost:.2f} |",
        "",
        "These phases exclude preflight, optimizer CPU time, the separate seed-0 comparison checks and the grouping experiment below.",
        "",
    ]
    return lines


def validate_groups(groups):
    if not isinstance(groups, list) or len(groups) != 2:
        raise ValueError("budget.json: expected two groups")
    for i, grouped in enumerate(groups):
        label = f"budget.json group {i}"
        if (
            not protocol.positive(grouped.get("wall_s"))
            or protocol.memory_status(grouped.get("ram"), grouped.get("vram")) != "ok"
        ):
            raise ValueError(f"{label}: invalid wall time or memory")
        points = grouped.get("points")
        if not isinstance(points, dict) or set(points) != set(map(str, SLICE)):
            raise ValueError(f"{label}: expected the eight grouped IDs")
        for p, values in points.items():
            if (
                not isinstance(values, list)
                or len(values) != len(grid.PROFILES)
                or not all(map(protocol.positive, values))
            ):
                raise ValueError(f"{label} ID {p}: invalid grouped times")


def render(data, plan, checks, *, directory=report.ROOT, comparison=None):
    grid.validate(data)
    validate_groups(checks.get("grouped"))
    if checks["spec"] != spec(data, plan):
        raise ValueError("Changed shortlist or source")
    original = link(
        directory, "original trajectories", comparison or directory / "comparison.md"
    )
    lines = [
        "# Budget and repeat measurements",
        "",
        environment.caption(data["machine"]),
        "",
        f"Post-process the {original} by prepending the default-equivalent ID to the first 19 proposals. "
        "This does not change the feedback those optimizers received.",
        "The table is fixed. Each method gets 20 distinct IDs including uniformly sampled replacements for duplicates.",
        "Gaps are means among eligible picks against the observed second-pass minimum.",
        "",
        "| Task | Method | Original duplicate share | Eligible / 50 | Mean gap % |",
        "|---|---|---:|---:|---:|",
    ]
    for task in grid.TASKS:
        train, _ = grid.table(data, task, 0)
        test, _ = grid.table(data, task, 1)
        ref = grid.winner(test)
        for method in compare.METHODS:
            rows = [
                r for r in plan["rows"] if r["task"] == task and r["method"] == method
            ]
            duplicate = mean(1 - len(set(r["order"][:CALLS])) / CALLS for r in rows)
            chosen = [test.get(compare.best(unique(r), train)) for r in rows]
            gaps = [compare.gap_percent(v, test[ref]) for v in chosen if v is not None]
            lines.append(
                f"| {task} | {method} | {duplicate:.1%} | {len(gaps)} | {report.shown(mean(gaps) if gaps else None)} |"
            )
    leaders = checks["spec"]["shortlist"]
    fresh = compare.checked_values(
        checks["rows"], set().union(*leaders.values()), "budget.json"
    )
    lines += [
        "",
        *accounting(data, plan, checks),
        "## Selection by repeated measurements",
        "",
        "Pool the six seed-0 candidate lists per workload. Remeasure the two best eligible alternatives and default in three new rounds.",
        "Select by the median across fresh processes. Show the untouched second-pass score separately. A dash indicates missing or ineligible.",
        "",
        "| Task | Alternatives | Selected | Fresh median ms | Second-pass ms | Fresh only s |",
        "|---|---|---|---:|---:|---:|",
    ]
    for task, points in leaders.items():
        p = grid.winner({i: fresh[task][i] for i in [-1, *points]})
        test, base = grid.table(data, task, 1)
        cost = sum(r["cost_s"] for r in checks["rows"] if r["point"] in [-1, *points])
        label = "default" if p == -1 else "—" if p is None else p
        lines.append(
            f"| {task} | {points} | {label} | {report.shown(fresh[task].get(p))} | {report.shown(base if p == -1 else test.get(p))} | {cost:.2f} |"
        )
    lines += [
        "",
        "## Eight settings per process",
        "",
        "Each row covers the same eight configurations and both tests. Wall time excludes the coordinator.",
        "Peak memory is shared across the grouped process. Eligibility decisions still use isolated processes.",
        "Timing differences include order, model reuse and run-to-run noise.",
        "",
        "| Pass | Isolated s | Grouped s | Ratio | Median absolute time change | Max change | Group RAM / VRAM MiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, g in zip((0, 1), checks["grouped"], strict=True):
        subset = [r for r in data["rows"] if r["point"] in SLICE and r["repeat"] == k]
        original = sum(r["wall_s"] for r in subset)
        diffs = [
            abs(new / old - 1)
            for r in subset
            for new, old in zip(g["points"][str(r["point"])], r["ms"], strict=True)
        ]
        lines.append(
            f"| {k + 1} | {original:.2f} | {g['wall_s']:.2f} | {original / g['wall_s']:.2f}x | {median(diffs):.2%} | {max(diffs):.2%} | {g['ram']:.0f} / {g['vram']:.0f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("live", "replay"):
        sub = modes.add_parser(name)
        sub.add_argument("--source", type=Path, default=report.ROOT)
        sub.add_argument(
            "--comparison",
            type=Path,
            help="Path to the matching comparison.md for the report link",
        )
        if name == "live":
            runner.inputs(sub)
        else:
            sub.add_argument("--out", type=Path, default=report.ROOT)
    args = parser.parse_args()
    data, plan = compare.load(args.source)
    if args.mode == "live":
        collect(args, data, plan)
    checks = json.loads((args.out / "budget.json").read_text(encoding="utf-8"))
    (args.out / "budget.md").write_text(
        render(data, plan, checks, directory=args.out, comparison=args.comparison),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
