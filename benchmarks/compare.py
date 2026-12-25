"""Run with python -m benchmarks.compare from the checkout."""

import csv
from contextlib import contextmanager
from math import cos, isfinite, pi
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numexpr
import numpy as np
import optuna
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, train_test_split
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

import hyponic as hp

from . import report
from .protocol import METHODS, cases

__all__ = ["METHODS", "main", "run"]

ROOT = Path(__file__).parent


def decode(task, point):
    if task == "diabetes":
        return {
            "max_depth": min(12, 1 + int(12 * point["x0"])),
            "min_samples_leaf": 0.01 + 0.24 * point["x1"],
        }
    return {key: 10.24 * value - 5.12 for key, value in point.items()}


def numerical(task, config):
    if task == "sphere":
        return sum(x * x for x in config.values())
    if task == "rastrigin":
        return sum(x * x + 10 * (1 - cos(2 * pi * x)) for x in config.values())
    raise ValueError(task)


class Diabetes:
    def __init__(self):
        self.x, self.xt, self.y, self.yt = train_test_split(
            *load_diabetes(return_X_y=True, scaled=False),
            test_size=0.2,
            random_state=42,
        )
        self.folds = list(KFold(3, shuffle=True, random_state=42).split(self.x))
        self.fits = 0

    def score(self, config, x, y, xv, yv):
        self.fits += 1
        model = DecisionTreeRegressor(random_state=42, **config).fit(x, y)
        return float(np.sqrt(np.mean((model.predict(xv) - yv) ** 2)))

    def validate(self, config):
        return np.mean(
            [
                self.score(config, self.x[i], self.y[i], self.x[j], self.y[j])
                for i, j in self.folds
            ]
        )

    def test(self, config):
        return self.score(config, self.x, self.y, self.xt, self.yt)


def search(method, batch, seed, space, budget, evaluate):
    if method == "default":
        evaluate(None)
    elif method == "tpe":
        study = optuna.create_study(
            sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=10)
        )
        for start in range(0, budget, batch):
            trials = [study.ask() for _ in range(min(batch, budget - start))]
            scores = [
                evaluate(
                    {k: t.suggest_float(k, *bounds) for k, bounds in space.items()}
                )
                for t in trials
            ]
            for trial, score in zip(trials, scores):
                study.tell(trial, score)
    else:
        hp.minimize(
            evaluate,
            space,
            method=method,
            seed=seed,
            max_evals=budget,
            population_size=batch,
        )


def run(task, method, batch, seed, checkpoints):
    return list(observations(task, method, batch, seed, checkpoints))


def observations(task, method, batch, seed, checkpoints):
    model = Diabetes() if task == "diabetes" else None
    space = {f"x{i}": (0.0, 1.0) for i in range(2 if model else 5)}
    seen, rows, errors = set(), [], []
    calls, best, winner = 0, float("inf"), None
    start = perf_counter()

    def snapshot(status="complete", failure=""):
        return {
            "task": task,
            "method": method,
            "batch": batch,
            "seed": seed,
            "calls": calls,
            "unique": len(seen),
            "best": best if winner is not None else "",
            "test": "",
            "fits": model.fits if model else 0,
            "errors": len(errors),
            "reasons": "|".join(errors),
            "seconds": perf_counter() - start,
            "refit_seconds": "",
            "status": status,
            "failure": failure,
        }

    def evaluate(point):
        nonlocal calls, best, winner
        config = {} if point is None else decode(task, point)
        calls += 1
        seen.add(tuple(config.items()))
        try:
            score = model.validate(config) if model else numerical(task, config)
            if not isfinite(score):
                raise ValueError("nonfinite objective")
        except (ValueError, ArithmeticError, TimeoutError) as exc:
            errors.append(type(exc).__name__)
            score = float("inf")
        if score < best:
            best, winner = score, config
        if calls in checkpoints:
            rows.append(
                snapshot("complete" if winner is not None else "no_valid_score")
            )
        # Random has no feedback and initializes with a single draw. Keep it
        # drawing after a failed first call. Only real scores can win above.
        if method == "random" and not isfinite(score):
            return np.finfo(float).max
        return score

    try:
        search(method, batch, seed, space, checkpoints[-1], evaluate)
    except (Exception, KeyboardInterrupt) as exc:
        yield from (row for row in rows if row["calls"] < calls)
        if isinstance(exc, ValueError) and calls and calls == len(errors):
            yield snapshot("no_valid_score", type(exc).__name__)
            return
        yield snapshot("search_failed", type(exc).__name__)
        raise

    if winner is None or calls != checkpoints[-1]:
        yield from (row for row in rows if row["calls"] < calls)
        yield snapshot("no_valid_score" if winner is None else "incomplete")
        return
    yield from rows[:-1]
    final = rows[-1]
    if model:
        refit_start = perf_counter()
        try:
            test = model.test(winner)
            if not isfinite(test):
                raise ValueError("nonfinite test loss")
            final["test"] = test
        except (Exception, KeyboardInterrupt) as exc:
            final.update(
                status="refit_failed",
                failure=type(exc).__name__,
                fits=model.fits,
                refit_seconds=perf_counter() - refit_start,
            )
            yield final
            if not isinstance(exc, (ValueError, ArithmeticError, TimeoutError)):
                raise
            return
        final.update(fits=model.fits, refit_seconds=perf_counter() - refit_start)
    yield final


def suite():
    for task, method, batch, seed, checkpoints in cases():
        yield from observations(task, method, batch, seed, checkpoints)


@contextmanager
def single_worker():
    previous = numexpr.set_num_threads(1)
    verbosity = optuna.logging.get_verbosity()
    try:
        if numexpr.get_num_threads() != 1:
            raise RuntimeError("Could not limit NumExpr to one thread")
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        with threadpool_limits(limits=1):
            yield
    finally:
        numexpr.set_num_threads(previous)
        optuna.logging.set_verbosity(verbosity)


def main():
    with NamedTemporaryFile(
        mode="w",
        newline="",
        encoding="utf-8",
        dir=ROOT,
        prefix="runs-",
        suffix=".partial.csv",
        delete=False,
    ) as file:
        journal = Path(file.name)
        print(f"Writing {journal.name}", flush=True)
        writer = None
        failed = False
        with single_worker():
            for row in suite():
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                failed |= row["status"] != "complete"
    if failed or writer is None:
        raise RuntimeError(f"Incomplete benchmark. Inspect {journal.name}")
    report.main(journal)


if __name__ == "__main__":
    main()
