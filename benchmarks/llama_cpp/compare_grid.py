"""Compare finite searches without consulting the second table during selection."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from statistics import mean, median

import optuna

from . import environment, experiment, grid, joint, measure, report, runner

METHODS = ("random", "tpe1", "tpe5", "ga", "pso", "iwpso")
SEEDS = range(50)


def budgets(task):
    return (10, 20) if task == "short" else (10, 20, 50)


def digest(value):
    encoded = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def trace(task, train, method, seed, *, start=None, limit=None, expanded=False):
    points = grid.ids(task, expanded=expanded)
    if set(points) != set(train):
        raise ValueError("Unexpected search domain")
    axes = dict(
        t=range(2), layers=range(2), flash=range(2), pair=range(len(points) // 8)
    )

    def decode(values):
        i = 0
        for key, axis in axes.items():
            i = i * len(axis) + values[key]
        return points[i]

    budget = max(budgets(task))
    search = experiment.Search(method, seed, axes=axes, budget=budget, decoder=decode)
    if start is not None:
        if method != "tpe5" or len(start) != experiment.BATCH:
            raise ValueError("Expected one TPE startup batch")
        for p in start:
            i = points.index(p)
            params = {}
            for key, axis in reversed(axes.items()):
                i, params[key] = divmod(i, len(axis))
            search.study.enqueue_trial(params)
    order = []
    while len(order) < (budget if limit is None else limit):
        batch = search.ask()
        # A failed cap check must rank behind every measured duration.
        search.tell_losses(
            [train[p] if train[p] is not None else 30000.0 for p in batch]
        )
        order.extend(batch)
    if start is not None and order[: len(start)] != start:
        raise ValueError("Startup batch did not match")
    return order


def best(order, train):
    return grid.winner({p: train[p] for p in order})


def freeze(training):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows = []
    for task in grid.TASKS:
        train = training[task]
        for method, seed in product(METHODS, SEEDS):
            order = trace(task, train, method, seed)
            picks = [best(order[:n], train) for n in budgets(task)]
            rows.append(
                dict(task=task, method=method, seed=seed, order=order, picks=picks)
            )
    return dict(training=digest(training), rows=rows)


def training(data):
    return {task: grid.table(data, task, 0)[0] for task in grid.TASKS}


def validate(plan, train):
    keys = list(product(grid.TASKS, METHODS, SEEDS))
    if plan["training"] != digest(train) or len(plan["rows"]) != len(keys):
        raise ValueError("Changed training table or incomplete search")
    for row, (task, method, seed) in zip(plan["rows"], keys, strict=True):
        calls = row["order"]
        if (
            (row["task"], row["method"], row["seed"]) != (task, method, seed)
            or len(calls) != max(budgets(task))
            or not set(calls) <= set(train[task])
            or (method == "random" and len(set(calls)) != len(calls))
            or row["picks"] != [best(calls[:n], train[task]) for n in budgets(task)]
        ):
            raise ValueError("Invalid trace or selection")


def verify(data, plan):
    """Regenerate actual proposals rather than just checking their argmins."""
    train = training(data)
    validate(plan, train)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for row in plan["rows"]:
        task, method, seed = row["task"], row["method"], row["seed"]
        if trace(task, train[task], method, seed) != row["order"]:
            raise ValueError(
                f"Trajectory mismatch: {task} {method} seed {seed}. Check the pinned versions."
            )


def save_plan(folder, plan):
    # One trajectory per line keeps the frozen choices inspectable.
    path = folder / "choices.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for record in [{"training": plan["training"]}, *plan["rows"]]:
            print(json.dumps(record, separators=(",", ":")), file=out)


def load(folder=report.ROOT):
    data = grid.load(folder)
    meta, *rows = map(
        json.loads, (folder / "choices.jsonl").read_text(encoding="utf-8").splitlines()
    )
    plan = dict(training=meta["training"], rows=rows)
    validate(plan, training(data))
    return data, plan


def gap_percent(value, reference):
    """The median of three PG samples is an integer number of nanoseconds."""
    ns, base = round(value * 1_000_000), round(reference * 1_000_000)
    if min(ns, base) <= 0:
        raise ValueError("Expected positive PG durations in nanoseconds")
    # Subtract before dividing so the inclusive 5% boundary is exactly 5.0.
    return 100 * (ns - base) / base


def evaluate(rows, task, test):
    """Report failure counts separately from the gaps conditional on success."""
    ref = grid.winner(test)
    for i, n in enumerate(budgets(task)):
        for method in METHODS:
            runs = [
                row for row in rows if row["task"] == task and row["method"] == method
            ]
            times = [test.get(row["picks"][i]) for row in runs]
            gaps = [gap_percent(v, test[ref]) for v in times if v is not None]
            distinct = mean(len(set(r["order"][:n])) for r in runs)
            yield dict(
                task=task,
                method=method,
                n=n,
                unique=distinct,
                success=len(gaps),
                hits=sum(g <= 5 for g in gaps),
                runs=len(runs),
                gap=mean(gaps) if gaps else None,
                mid=median(gaps) if gaps else None,
            )


def selected(plan):
    return {
        r["picks"][1]
        for r in plan["rows"]
        if r["seed"] == 0 and r["picks"][1] is not None
    }


def confirm(session, points, prefix, seed):
    host = session.manifest["machine"]
    settings = grid.settings(host["threads"])
    rows = []
    for k, p in joint.schedule(points, 3, seed):
        setting = None if p == -1 else settings[p]
        record = joint.run(session, f"{prefix}-{k}-{p}", setting, grid.PROFILES)
        rows.append(joint.observation(record, p, k))
    return rows


def recheck(args, data, plan):
    spec = dict(
        name="seed-zero-check-v1", plan=digest(plan), grid=digest(data), order=144
    )
    with measure.device() as used:
        session = measure.Session(args, used, spec)
        if session.manifest["machine"] != data["machine"]:
            raise ValueError("Measurement host changed")
        rows = confirm(session, selected(plan), "check", 144)
        measure.save(args.out / "checks.json", dict(spec=spec, rows=rows))


def checked_values(rows, points, source="checks.json"):
    values = joint.panel(rows, points, 3, 2, source)
    return {
        task: {
            p: pair[0 if task == "short" else 1]
            if task != "limited"
            or max(r["vram"] for r in rows if r["point"] == p) <= grid.CAP
            else None
            for p, pair in values.items()
        }
        for task in grid.TASKS
    }


def confirmed(data, plan, checks):
    if checks["spec"] != dict(
        name="seed-zero-check-v1", plan=digest(plan), grid=digest(data), order=144
    ):
        raise ValueError("Unrelated confirmation")
    return checked_values(checks["rows"], selected(plan))


def render(data, plan, checks):
    live = confirmed(data, plan, checks)
    lines = [
        "# Optimizer comparison",
        "",
        environment.caption(data["machine"]),
        "",
        "Choose on pass one and score the same ID on pass two. A smaller gap to the observed second-pass minimum is better.",
        "Mean and median gaps include eligible results only. Hit counts include all seeds in the denominator.",
        "Each duplicate costs one call. Seeds share the same two measured tables, so the 50 runs describe search variation only.",
        "",
        "| Task | Calls | Method | Mean distinct | Eligible | Within 5% | Mean gap % | Median gap % |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for task in grid.TASKS:
        test, _ = grid.table(data, task, 1)
        for r in evaluate(plan["rows"], task, test):
            lines.append(
                f"| {task} | {r['n']} | {r['method']} | {r['unique']:.1f} | {r['success']}/{r['runs']} | {r['hits']}/{r['runs']} | {report.shown(r['gap'])} | {report.shown(r['mid'])} |"
            )
    lines += [
        "",
        "## Fresh measurements at 20 calls, seed 0",
        "",
        "Three new shuffled rounds for each unique pick and default. Times are median PG milliseconds.",
        "A dash indicates no eligible pick or a failed memory cap. Shared IDs use the same observations.",
        "",
        "| Task | Method | ID | Fresh ms | Fresh default ms |",
        "|---|---|---:|---:|---:|",
    ]
    for r in plan["rows"]:
        if r["seed"] == 0:
            task = r["task"]
            p = r["picks"][1]
            lines.append(
                f"| {task} | {r['method']} | {p if p is not None else '—'} | {report.shown(live[task].get(p))} | {report.shown(live[task][-1])} |"
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("search").add_argument("--source", type=Path, required=True)
    modes.add_parser("verify").add_argument("--source", type=Path, default=report.ROOT)
    for name in ("live", "replay"):
        sub = modes.add_parser(name)
        sub.add_argument("--source", type=Path, default=report.ROOT)
        if name == "live":
            runner.inputs(sub)
        else:
            sub.add_argument("--out", type=Path, default=report.ROOT)
    args = parser.parse_args()
    if args.mode == "search":
        save_plan(args.source, freeze(training(grid.load(args.source))))
        return
    data, plan = load(args.source)
    if args.mode == "verify":
        verify(data, plan)
        print(f"Verified {len(plan['rows'])} search trajectories")
        return
    if args.mode == "live":
        recheck(args, data, plan)
    checks = json.loads((args.out / "checks.json").read_text(encoding="utf-8"))
    (args.out / "comparison.md").write_text(
        render(data, plan, checks), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
