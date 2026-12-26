"""Replay a memory-constrained llama.cpp search on CPU with no model or network.

The rows come from benchmarks/discrete/smol.json, in grid ID order.
Each recorded process ran PG1536+24 and PG128+96. We minimize the long
request latency and charge the full original evaluation, including both
profiles, setup, memory release checks and parsing. The second pass is an
offline check, excluded from the cost. Replaying this table uses no GPU.
The cap filters results after each trial. A trial can exceed the cap.
A full sweep needs 24 slots. If the grid fits your budget, comparing every
row avoids missing a feasible setting.
"""

import argparse
import hashlib
import json
import sqlite3
from contextlib import nullcontext
from itertools import product

import hyponic as hp

SPACE = {
    "threads": [2, 8],
    "layers": [32, 33],
    "flash": ["off", "on"],
    "batch_ubatch": [(128, 128), (256, 128), (2048, 512)],
}
GRID = [dict(zip(SPACE, values)) for values in product(*SPACE.values())]
BASE = 23  # Effective default on the measurement host.
SLOTS = 20

# pass0: latency (nearest us), peak device memory (ceiling MiB), attempt cost_s (nearest ms).
SEARCH = [
    (318438, 709, 3618),
    (344049, 701, 3660),
    (241105, 809, 3138),
    (235269, 681, 3007),
    (268277, 673, 2987),
    (167021, 761, 2609),
    (326877, 715, 3636),
    (353846, 711, 4080),
    (214191, 813, 2960),
    (210512, 691, 2798),
    (239169, 685, 2911),
    (130230, 767, 2440),
    (335000, 709, 3862),
    (358410, 701, 3659),
    (240979, 809, 3473),
    (244482, 681, 2884),
    (268813, 673, 3008),
    (151504, 761, 2504),
    (295864, 715, 3553),
    (346642, 711, 3786),
    (220784, 813, 3784),
    (216318, 691, 2845),
    (319048, 685, 3937),
    (134788, 767, 2381),
]
# pass1: a separate latency and peak reading. Used only after selection.
CHECK = [
    (302849, 709),
    (331040, 701),
    (235992, 809),
    (236437, 681),
    (275977, 673),
    (174240, 761),
    (265101, 715),
    (303042, 711),
    (217103, 813),
    (196757, 691),
    (232833, 685),
    (129981, 767),
    (315035, 709),
    (358872, 701),
    (231960, 809),
    (248419, 681),
    (270620, 673),
    (144194, 761),
    (293796, 715),
    (336906, 711),
    (217494, 813),
    (201741, 691),
    (221421, 685),
    (134625, 767),
]


def evaluate(params):
    latency, peak, cost = SEARCH[GRID.index(params)]
    return hp.Measurement(latency, cost, constraints=(peak,))


def journal(path, run_id):
    # The table is deterministic. A live timing service would need fresh calls.
    content = json.dumps([GRID, SEARCH, CHECK], separators=(",", ":")).encode()
    versions = dict(
        data=hashlib.sha256(content).hexdigest(),
        model="SmolLM2-360M-Q4_K_M",
        evaluator="pg1536+24-v1",
    )
    return hp.Journal(
        path,
        run_id=run_id,
        versions=versions,
        deterministic=True,
        cost_bound=max(r[2] for r in SEARCH),
    )


def make_study(memory, log=None):
    return hp.Study(
        SPACE,
        method="local",
        initial=[GRID[BASE]],
        limits=(memory,),
        seed=42,
        population_size=5,
        max_evals=SLOTS,
        unique=True,
        journal=log,
    )


def search(memory, log=None, pause_after=None):
    study = make_study(memory, log)
    if study.unresolved:
        # A table row alone cannot prove that a reserved attempt ran.
        ids = [t.id for t in study.unresolved]
        raise RuntimeError(
            f"Unresolved IDs {ids} in run {log.run_id}. "
            f"{log.budget.reserved} ms reserved. Reconcile with the executor before resuming."
        )
    restored = len(study.trials)
    if pause_after is None:
        study.run(evaluate)
    else:
        for _ in range(pause_after):
            batch = study.ask(1)
            if not batch:
                break
            trial = batch[0]
            study.tell(trial.id, evaluate(trial.params))
    if log is not None:
        trials = study.trials
        new = trials[restored:]
        cached = sum(t.status == "cached" for t in new)
        print(
            f"Run {log.run_id} | restored {restored} | new evaluations {len(new) - cached} | "
            f"new cache hits {cached} | slots left {SLOTS - len(trials)}"
        )
        print(
            f"Confirmed {log.budget.confirmed} ms | reserved {log.budget.reserved} ms"
        )
    return study


def report(study, requests):
    result = study.result
    (memory,) = study.limits
    trials = study.trials
    cost = sum(t.cost for t in trials)
    print(
        f"SmolLM2 replay | {memory} MiB cap | {len(trials)}/{SLOTS} slots | "
        f"{result.n_evals} evaluations | recorded run cost {cost / 1000:.3f} s"
    )
    cached = [t for t in trials if t.status == "cached"]
    if cached:
        avoided = sum(SEARCH[GRID.index(t.params)][2] for t in cached)
        print(
            f"Same trials without cache {(cost + avoided) / 1000:.3f} s | "
            "estimates use only this run's charges, including restored evaluations"
        )
    peaks = [t.constraints[0] for t in trials if t.constraints]
    if peaks:
        print(
            f"Selection only | above cap {sum(p > memory for p in peaks)}/{len(peaks)} | "
            f"highest observed peak {max(peaks)} MiB"
        )
    if result.best_params is None:
        print("No feasible setting among the evaluated points.")
        return
    winner = GRID.index(result.best_params)
    print(
        f"Selected ID {winner} | {result.best_value / 1000:.3f} ms in search | {result.best_params}"
    )
    base_us, base_peak = CHECK[BASE]
    check_us, check_peak = CHECK[winner]
    print(
        f"Check | baseline ID {BASE}: {base_us / 1000:.3f} ms, {base_peak} MiB | "
        f"ID {winner}: {check_us / 1000:.3f} ms, {check_peak} MiB"
    )
    if check_peak > memory:
        print("The selection failed the independent memory check.")
    elif base_peak > memory:
        print("Selection fits. Baseline exceeds the cap. Payback is undefined.")
    else:
        saving = base_us - check_us
        net = saving * requests - cost * 1000
        print(f"Net time saved over {requests} requests: {net / 1e6:+.3f} s")
        if saving > 0:
            threshold = (cost * 1000 + saving - 1) // saving
            print(f"Break-even: {threshold} requests (estimate from one check pair)")
        else:
            print("No faster than baseline. No finite break-even.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--memory",
        type=int,
        default=737,
        help="maximum observed device MiB for selection",
    )
    parser.add_argument("--requests", type=int, default=20000, help="serial requests")
    parser.add_argument("--journal", help="SQLite file to create or reopen")
    parser.add_argument(
        "--run-id", help="reopen a run or use a new name to share cached readings"
    )
    parser.add_argument(
        "--pause-after", type=int, help="stop after this many new evaluations"
    )
    args = parser.parse_args()
    if args.journal is not None and not args.journal.strip():
        parser.error("--journal requires a file path")
    if (args.pause_after is not None or args.run_id is not None) and not args.journal:
        parser.error("--pause-after and --run-id require --journal")
    if args.pause_after is not None and not 1 <= args.pause_after < SLOTS:
        parser.error(f"--pause-after must be between 1 and {SLOTS - 1}")
    if args.run_id is not None and not args.run_id.strip():
        parser.error("--run-id must be nonempty")
    if args.memory < 0 or args.requests < 1:
        parser.error("Use a nonnegative MiB cap and a positive number of requests.")
    session = (
        journal(args.journal, args.run_id or "default")
        if args.journal
        else nullcontext()
    )
    try:
        with session as log:
            # SQLite reports an empty filename for in-memory and temporary databases.
            if (
                log is not None
                and not log.db.execute("PRAGMA database_list").fetchone()[2]
            ):
                parser.error("--journal requires a persistent SQLite file")
            study = search(args.memory, log, args.pause_after)
            if study.done:
                report(study, args.requests)
            else:
                print("Paused. Repeat the command without --pause-after to continue.")
    except sqlite3.Error as error:
        parser.error(f"Cannot use SQLite journal {args.journal!r}: {error}")
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
