"""Interleave independent searches on one GPU. No observation cache."""

import argparse
import csv
import json
import math
import random
from itertools import product
from time import perf_counter

import optuna

import hyponic as hp

from . import measure, protocol, runner

METHODS = ("random", "tpe", "iwpso")
SEEDS = (11, 29, 47)
BATCH = 5
BUDGETS = (10, 20)
RECHECKS = 3
GRID = protocol.grid()
SMALL = [
    i
    for i, c in enumerate(GRID)
    if c.threads in (2, 8)
    and c.batch == c.ubatch
    and c.batch in (128, 256)
    and c.layers == 25
]
AXES = dict(
    threads=protocol.THREADS,
    pair=protocol.BATCHES,
    layers=protocol.LAYERS,
    flash=protocol.FLASH,
)


def decode(indices):
    values = {k: choices[indices[k]] for k, choices in AXES.items()}
    return GRID.index(
        protocol.Setting(
            values["threads"], *values["pair"], values["layers"], values["flash"]
        )
    )


class Search:
    def __init__(self, method, seed, *, axes=AXES, budget=BUDGETS[-1], decoder=decode):
        self.axes = axes
        self.decoder = decoder
        self.batch = 1 if method == "tpe1" else BATCH
        self.tpe = method in ("tpe", "tpe1", "tpe5")
        if self.tpe:
            sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=BATCH)
            self.study = optuna.create_study(sampler=sampler, direction="minimize")
        else:
            space = {k: list(range(len(v))) for k, v in axes.items()}
            self.study = hp.Study(
                space,
                method=method,
                seed=seed,
                population_size=BATCH,
                max_evals=budget,
            )

    def ask(self):
        if self.tpe:
            self.trials = [self.study.ask() for _ in range(self.batch)]
            for trial in self.trials:
                for k, v in self.axes.items():
                    trial.suggest_int(k, 0, len(v) - 1)
        else:
            self.trials = self.study.ask(self.batch, repeat=True)
        if len(self.trials) != self.batch:
            raise RuntimeError("Unexpected partial generation")
        return [self.decoder(t.params) for t in self.trials]

    def tell(self, rows):
        self.tell_losses([-row["tg"] if row["status"] == "ok" else 0.0 for row in rows])

    def tell_losses(self, losses):
        for trial, loss in zip(self.trials, losses, strict=True):
            self.study.tell(trial if self.tpe else trial.id, loss)


def attempt(session, phase, method, seed, index, point, profile=runner.SHORT):
    key = f"{phase}-{method}-{seed}-{index}"
    setting = None if point == -1 else GRID[point]
    result = session.measure(key, setting, profile)
    row = dict(phase=phase, method=method, seed=seed, index=index, point=point)
    for field in (
        "status",
        "pp",
        "tg",
        "ram",
        "vram",
        "samples",
        "setup_s",
        "warmup_s",
        "steady_s",
        "wall_s",
        "cost_s",
    ):
        row[field] = result.get(field)
    for metric in ("pp", "tg"):
        row[metric + "_min"], row[metric + "_max"] = result.get(
            metric + "_range", (None, None)
        )
    return row


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys([*rows[0], "elapsed_s"])),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def searches(session):
    rng = random.Random(741)
    rows = []
    studies = {}
    totals = {}
    order = list(product(METHODS, SEEDS))
    controls = 0
    for start in range(0, BUDGETS[-1], BATCH):
        rng.shuffle(order)
        for block, run in enumerate(order):
            if block % 3 == 0:
                rows.append(attempt(session, "control", "default", 0, controls, -1))
                controls += 1
            method, seed = run
            before = perf_counter()
            if run not in studies:
                studies[run] = Search(*run)
                totals[run] = 0
            points = studies[run].ask()
            ask = perf_counter() - before
            batch = [
                attempt(session, "search", method, seed, start + i + 1, p)
                for i, p in enumerate(points)
            ]
            before = perf_counter()
            studies[run].tell(batch)
            tell = perf_counter() - before
            # Reconstruct the original search clock on restart, excluding other runs.
            checkpoint = session.root / f"clock-{method}-{seed}-{start}.json"
            if checkpoint.exists():
                ask, tell = json.loads(checkpoint.read_text())
                if any(
                    type(x) not in (int, float) or not math.isfinite(x) or x < 0
                    for x in (ask, tell)
                ):
                    raise ValueError(f"{checkpoint}: invalid optimizer clock")
            else:
                measure.save(checkpoint, [ask, tell])
            for i, row in enumerate(batch):
                totals[run] += (
                    row["cost_s"]
                    + (ask if i == 0 else 0)
                    + (tell if i == BATCH - 1 else 0)
                )
                row["elapsed_s"] = totals[run]
            rows.extend(batch)
            print(method, seed, start + BATCH, [r["status"] for r in batch], flush=True)
    rows.append(attempt(session, "control", "default", 0, controls, -1))
    return rows


def groups(rows):
    return {
        (m, s): [
            r
            for r in rows
            if r["phase"] == "search" and r["method"] == m and r["seed"] == s
        ]
        for m, s in product(METHODS, SEEDS)
    }


def checkpoints(rows):
    trajectories = groups(rows)
    horizon = min(traj[-1]["elapsed_s"] for traj in trajectories.values())
    for (method, seed), traj in trajectories.items():
        for label in (*BUDGETS, "time"):
            run = (
                [r for r in traj if r["elapsed_s"] <= horizon]
                if label == "time"
                else traj[:label]
            )
            best = max(
                (r for r in run if r["status"] == "ok"),
                key=lambda r: r["tg"],
                default=None,
            )
            yield method, seed, label, run, best


def repeat(session, points, phase, profile, seed):
    rng = random.Random(seed)
    ordered = sorted(set(points) | {-1})
    rows = []
    for rep in range(RECHECKS):
        rng.shuffle(ordered)
        for point in ordered:
            rows.append(
                attempt(
                    session,
                    phase,
                    "default" if point == -1 else "candidate",
                    rep,
                    point,
                    point,
                    profile,
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runner.inputs(parser)
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with measure.device() as used:
        session = measure.Session(args, used)
        rows = searches(session)
        write_csv(args.out / "search.csv", rows)
        selected = {best["point"] for *_, best in checkpoints(rows) if best is not None}
        print("Selected", sorted(selected), "Reference grid", SMALL, flush=True)
        rows += repeat(session, selected.union(SMALL), "confirm", runner.SHORT, 852)
        write_csv(args.out / "short.csv", rows)


if __name__ == "__main__":
    main()
