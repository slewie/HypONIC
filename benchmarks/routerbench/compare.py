"""Run one validation sweep. No test outcomes or prompts enter selection."""

import csv
import json
import math
from dataclasses import asdict, dataclass
from time import perf_counter

import optuna

import hyponic as hp
from benchmarks.compare import single_worker

from .data import ROOT, digest, read_outcomes, read_table
from .policy import SPACE, Policy, Router, Validation, decode, definition, grid
from .protocol import BUDGETS, METHODS, SEEDS, TARGETS, Limits, Score


@dataclass(frozen=True)
class Run:
    method: str
    seed: int = -1
    batch: int = 1

    def checkpoints(self):
        return {
            "cheap": (1,),
            "strong": (1,),
            "length": (202,),
            "mix": (101,),
            "grid": (math.prod(map(len, SPACE.values())),),
        }.get(self.method, BUDGETS)


def runs():
    for method in ("cheap", "strong", "length", "grid"):
        yield Run(method)
    for seed in SEEDS:
        yield Run("mix", seed)
        for method, batch in METHODS:
            yield Run(method, seed, batch)


def reference(run):
    if run.method == "grid":
        yield from grid()
    elif run.method == "length":
        for kind in ("long", "short"):
            for cut in range(101):
                yield Policy(kind, cut)
    elif run.method == "mix":
        for cut in range(101):
            yield Policy("mix", cut, seed=run.seed)
    elif run.method in ("cheap", "strong"):
        yield Policy(run.method)
    else:
        raise ValueError(run)


def propose(run, budget, evaluate):
    if run.method == "tpe":
        study = optuna.create_study(
            sampler=optuna.samplers.TPESampler(seed=run.seed, n_startup_trials=10)
        )
        for start in range(0, budget, run.batch):
            trials = [study.ask() for _ in range(min(run.batch, budget - start))]
            policies = [
                decode(
                    {k: t.suggest_int(k, 0, len(axis) - 1) for k, axis in SPACE.items()}
                )
                for t in trials
            ]
            scores = [evaluate(policy) for policy in policies]
            for t, score in zip(trials, scores):
                study.tell(t, score)
    elif run.method in ("random", "iwpso"):
        search = hp.Study(
            SPACE,
            method=run.method,
            max_evals=budget,
            seed=run.seed,
            population_size=run.batch,
        )
        search.run(lambda cfg: evaluate(decode(cfg)))
    else:
        for policy in reference(run):
            evaluate(policy)


def trajectory(run, validation, budget):
    events = []
    start = perf_counter()

    def evaluate(policy):
        try:
            score = validation.score(policy)
            feedback = validation.limits.loss(score)
            event = dict(score=asdict(score), error=None)
        except (ValueError, ArithmeticError, TimeoutError) as exc:
            # Worse than every finite-panel loss. Never selectable as a winner.
            feedback = len(validation.prompts) + 2
            event = dict(score=None, error=type(exc).__name__)
        events.append(
            dict(policy=asdict(policy), seconds=perf_counter() - start, **event)
        )
        return feedback

    propose(run, budget, evaluate)
    return events


def winners(run, events, limits, checkpoints):
    cardinality = math.prod(map(len, SPACE.values()))
    expected = (
        min(checkpoints[-1], cardinality) if run.method == "random" else checkpoints[-1]
    )
    if len(events) != expected:
        raise ValueError(f"Incomplete trajectory for {run}")
    for budget in checkpoints:
        prefix = events[:budget]
        unique = len({Policy(**event["policy"]) for event in prefix})
        if run.method == "random" and unique != len(prefix):
            raise ValueError("Repeated Random configuration")
        valid = [e for e in prefix if e["error"] is None]
        if not valid:
            raise ValueError(f"No valid score for {run}")
        for target in TARGETS:
            best = min(valid, key=lambda e: limits.rank(Score(**e["score"]), target))
            score = Score(**best["score"])
            yield dict(
                **asdict(run),
                budget=budget,
                calls=len(prefix),
                unique=unique,
                errors=len(prefix) - len(valid),
                seconds=prefix[-1]["seconds"],
                target=target,
                policy=best["policy"],
                validation=best["score"],
                feasible=limits.feasible(score, target),
            )


def select(logs, limits):
    rows = []
    for run, log in zip(runs(), logs, strict=True):
        if asdict(run) != log["run"]:
            raise ValueError(f"Missing or misplaced run {run}")
        rows.extend(winners(run, log["events"], limits, run.checkpoints()))
    return rows


def train(directory):
    features = read_table(directory, "train", "inputs")
    return Router([r[3] for r in features], read_outcomes(directory, "train", features))


def fingerprint(directory):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    # Input revision and splits must match. Holdout labels play no part in selection.
    splits = manifest["splits"]
    return digest(
        json.dumps(
            [
                manifest["sha256"],
                splits["train"],
                splits["validation"],
                splits["test"]["inputs"],
            ],
            sort_keys=True,
        ).encode()
    )


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def export(frozen, path):
    """Keep the deterministic validation choices independent of machine timing."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            "method,batch,seed,budget,calls,unique,errors,target,kind,cut,vocab,alpha,hits,nanodollars,feasible".split(
                ","
            )
        )
        for r in frozen["rows"]:
            p = r["policy"]
            writer.writerow(
                [
                    r["method"],
                    r["batch"],
                    r["seed"],
                    r["budget"],
                    r["calls"],
                    r["unique"],
                    r["errors"],
                    r["target"],
                    p["kind"],
                    p["cut"],
                    p["vocab"],
                    p["alpha"],
                    r["validation"]["hits"],
                    r["validation"]["cost"],
                    int(r["feasible"]),
                ]
            )


def freeze(directory=ROOT):
    with single_worker():
        start = perf_counter()
        router = train(directory)
        trained = perf_counter()
        inputs = read_table(directory, "validation", "inputs")
        val = Validation.prepare(
            router,
            [r[3] for r in inputs],
            read_outcomes(directory, "validation", inputs),
        )
        ready = perf_counter()
        logs = []
        for run in runs():
            events = trajectory(run, val, run.checkpoints()[-1])
            logs.append(dict(run=asdict(run), events=events))
    rows = select(logs, val.limits)
    journal = directory / "validation.json"
    write_json(journal, logs)
    frozen = dict(
        policy=definition(),
        data=fingerprint(directory),
        journal=digest(journal.read_bytes()),
        limits=asdict(val.limits),
        training_seconds=trained - start,
        prepare_seconds=ready - trained,
        rows=rows,
    )
    write_json(directory / "frozen.json", frozen)
    export(frozen, directory / "selections.csv")
    print(
        f"{len(logs)} runs, {len(rows)} frozen selections. Validation limits {val.limits}"
    )
    return frozen


def load_frozen(directory):
    frozen = json.loads((directory / "frozen.json").read_bytes())
    if frozen.get("policy") != definition():
        raise ValueError("Policy definition changed. Rerun comparison and replay.")
    raw = (directory / "validation.json").read_bytes()
    if frozen["data"] != fingerprint(directory) or frozen["journal"] != digest(raw):
        raise ValueError("Different inputs or validation journal")
    limits = Limits(**frozen["limits"])
    if frozen["rows"] != select(json.loads(raw), limits):
        raise ValueError("Selections do not match validation")
    return frozen


def oracle(outcomes):
    """Diagnostic upper bound on hits. This cannot route unseen questions."""
    a, b = outcomes.correct.T
    cheap, strong = outcomes.costs.T
    return (b > a) | ((b == a) & (strong < cheap))


if __name__ == "__main__":
    freeze()
