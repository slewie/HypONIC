"""Validate the locked pair of panels before scoring any policy."""

import csv
import json
from statistics import median

from .ledger import PLAN, Ledger, duration
from .rules import score, shortlist, usable
from .run import PHASES, digest, schedule, sources
from .search import compare, order, replay
from .workload import GRID, Workload

# Version 1 predates the failed-start recovery. Its archived searches never
# took that branch. Only the reviewed source pair can cross this boundary,
# and the audit must still reproduce every input and proposal below.
V1_SOURCE = "9e72c29cf44af6722a95d71468355c93fc25bd0a5d30484ee787d618a7e6a956"
V1_REPLAY = "8d335a15a0953a40596894efaf528e4ea661ab99070b6b035c0566153b5bb897"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def restore(data, meta, phase, block):
    seed = PLAN[meta["series"]]["start"] + block * 2 + PHASES.index(phase)
    jobs = list(schedule(seed, phase))
    lock = "-" if phase == "search" else meta["lock"]
    require(data["seed"] == seed and data["lock"] == lock, "Incorrect input or lock")
    log = Ledger.restore(
        data["ledger"],
        session=meta["session"],
        phase=phase,
        block=block,
        limit=len(jobs),
    )
    require(jobs == [(r["config"], r["role"]) for r in log.rows], "Incorrect schedule")
    require(all(r["status"] != "unknown" for r in log.rows), "Incomplete sweep")
    require(
        sum(r["work"] for r in log.rows) <= duration(data["sweeps_ns"]),
        "Impossible clock",
    )
    return log


def strip_times(obj):
    if isinstance(obj, dict):
        return {k: strip_times(v) for k, v in obj.items() if k != "coordinator"}
    if isinstance(obj, list):
        return list(map(strip_times, obj))
    return obj


def read_series(directory, series, audit=False):
    stopped = directory / "incomplete.json"
    if stopped.exists():
        state = json.loads(stopped.read_text())
        raise ValueError(
            f"Incomplete {state['phase']} after {state['completed']}/{PLAN[series]['blocks']} blocks"
        )
    meta = json.loads((directory / "manifest.json").read_text())
    frozen = directory / "frozen.json"
    plan = PLAN[series]
    require(
        meta["series"] == series and meta["version"] == PLAN["version"], "Wrong series"
    )
    require(
        0
        < duration(meta["search_end_ns"])
        < duration(meta["validation_end_ns"])
        <= plan["seconds"] * 10**9,
        "Invalid wall time",
    )
    require(
        meta["lock"] == digest(frozen)
        and json.loads(frozen.read_text())
        == {
            k: v
            for k, v in meta.items()
            if k not in ("lock", "validation", "validation_end_ns")
        },
        "Broken search lock",
    )
    if audit:
        current = sources()
        require(
            current == meta["source"]
            or (meta["source"], current) == (V1_SOURCE, V1_REPLAY),
            "Use the recorded source for full replay",
        )
    panels, inputs, workers = {}, set(), set()
    env = None
    for phase in PHASES:
        path = directory / (phase + ".jsonl")
        require(digest(path) == meta[phase], "Changed " + phase)
        lines = path.read_text().splitlines()
        require(len(lines) == plan["blocks"], "Missing blocks")
        panels[phase] = []
        for b, line in enumerate(lines):
            data = json.loads(line)
            log = restore(data, meta, phase, b)
            require(
                data["input"] not in inputs and data["process"] not in workers,
                "Reused input or worker",
            )
            inputs.add(data["input"])
            workers.add(data["process"])
            env = env or data["environment"]
            require(
                data["environment"] == env
                and env["blas"]
                and all(p["num_threads"] == 1 for p in env["blas"]),
                "Mixed environment",
            )
            if audit:
                require(Workload(data["seed"]).digest == data["input"], "Changed input")
            if phase == "search":
                runs = data["runs"]
                require(
                    [(p["method"], p["seed"]) for p in runs["paths"]] == list(order(b)),
                    "Mismatched paired runs",
                )
                if audit:
                    require(
                        strip_times(runs) == strip_times(compare(log)),
                        "Changed proposals",
                    )
            else:
                require(data["runs"] is None, "Validation cannot propose")
            panels[phase].append((log, data["runs"]))
    return meta, list(zip(panels["search"], panels["validation"], strict=True))


def validation(log):
    checked = {}
    for i in range(len(GRID)):
        group = [r for r in log.rows if r["config"] == i and r["role"] == "check"]
        if len(group) == PLAN["validation_rounds"] and all(map(usable, group)):
            checked[i] = median(r["latency"] for r in group)
    return checked


def paths(log, runs):
    grid = runs["grid"]
    rows = log.bill(grid, len(GRID))["rows"]
    require(
        [r["config"] for r in rows] == list(range(len(GRID)))
        and all(r["role"] == "first" for r in rows),
        "Invalid exhaustive search",
    )
    for j, item in enumerate(grid, 1):
        require(
            item["top"] == shortlist(rows[: j * PLAN["width"]]), "Invalid grid winner"
        )
    yield "grid", 0, "ordinary", "grid", grid
    for path in runs["paths"]:
        for rule in PLAN["rules"]:
            batches = replay(log, path, rule)
            yield (
                path["method"],
                path["seed"],
                rule,
                path["decisions"][rule]["reason"],
                batches,
            )


def evaluate(pairs):
    for block, ((log, runs), (check, _)) in enumerate(pairs):
        checked = validation(check)
        for method, seed, rule, reason, batches in paths(log, runs):
            budget = len(GRID) if method == "grid" else PLAN["budget"]
            for mode, deadline in (("calls", None), ("time", PLAN["deadline_ns"])):
                bill = log.bill(batches, budget, deadline)
                rows = bill["rows"]
                full = len(rows) == budget
                yield dict(
                    block=block,
                    method=method,
                    seed=seed,
                    rule=rule,
                    mode=mode,
                    reason=reason if full else "deadline",
                    ids=" ".join(str(r["config"]) for r in rows),
                    work=bill["work"],
                    coordinator=bill["coordinator"],
                    repeat_ns=bill["repeat"],
                    **score(bill, checked),
                )


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def table(rows, mode):
    from statistics import mean

    lines = [
        "| Method | Rule | Paths | Calls / unique | Seen / top two / won | Confirmed | Errors / over cap | Repeat work | Work + coord (ms) | Saved (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in [*PLAN["methods"], "grid"]:
        for rule in PLAN["rules"]:
            group = [
                r
                for r in rows
                if (r["mode"], r["method"], r["rule"]) == (mode, method, rule)
            ]
            if not group:
                continue

            def total(key):
                return sum(r[key] for r in group)

            def avg(key):
                return mean(r[key] for r in group)

            share = total("repeat_ns") / max(1, total("cost"))
            lines.append(
                f"| {method} | {rule} | {len(group)} | {avg('attempts'):.1f} / {avg('unique'):.1f} "
                f"| {total('seen')} / {total('top')} / {total('won')} | {total('confirmed')} "
                f"| {total('errors')} / {total('violations')} | {share:.1%} "
                f"| {avg('work') / 1e6:.2f} + {avg('coordinator') / 1e6:.2f} | {avg('saving') / 1e6:+.2f} |"
            )
    return "\n".join(lines)


def summary(rows):
    from statistics import mean

    baseline = mean(r["baseline"] for r in rows) * PLAN["requests"] / 1e6
    return (
        f"Retaining ID 14 costs {baseline:.2f} ms on average, with zero search cost and zero savings. "
        "Savings include the cost of search. Counts reflect shared panels. "
        "Calls, unique IDs and times are means. Repeat work is the fraction of total search cost spent measuring repeats.\n\n"
        "### Full budgets (20 calls, 36 for the exhaustive reference)\n\n"
        + table(rows, "calls")
        + "\n\n### Affordable prefix at 55 ms\n\n"
        + table(rows, "time")
        + "\n"
    )


def main():
    import argparse
    from pathlib import Path

    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=("development", "evaluation"))
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Regenerate inputs and proposals with the recorded code and dependencies.",
    )
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        _, pairs = read_series(args.directory, args.series, args.audit)
        rows = list(evaluate(pairs))
    if args.csv:
        write_csv(args.csv, rows)
    print(summary(rows), end="")


if __name__ == "__main__":
    main()
