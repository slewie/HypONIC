"""Run with python -m benchmarks.compare from the checkout."""
import csv
from math import cos, isfinite, pi
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, train_test_split
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

import hyponic as hp

ROOT = Path(__file__).parent
METHODS = (("random", 1), ("iwpso", 10), ("tpe", 1), ("tpe", 10))
CHECKPOINTS = (20, 60, 200)


def decode(task, point):
    if task == "diabetes":
        return dict(max_depth=min(12, 1 + int(12 * point["x0"])),
                    min_samples_leaf=0.01 + 0.24 * point["x1"])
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
            *load_diabetes(return_X_y=True, scaled=False), test_size=0.2, random_state=42
        )
        self.folds = list(KFold(3, shuffle=True, random_state=42).split(self.x))
        self.fits = 0

    def score(self, config, x, y, xv, yv):
        self.fits += 1
        model = DecisionTreeRegressor(random_state=42, **config).fit(x, y)
        return float(np.sqrt(np.mean((model.predict(xv) - yv) ** 2)))

    def validate(self, config):
        return np.mean([self.score(config, self.x[i], self.y[i], self.x[j], self.y[j])
                        for i, j in self.folds])

    def test(self, config):
        return self.score(config, self.x, self.y, self.xt, self.yt)


def search(method, batch, seed, space, budget, evaluate):
    if method == "default":
        evaluate(None)
    elif method == "tpe":
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(
            seed=seed, n_startup_trials=10
        ))
        for start in range(0, budget, batch):
            trials = [study.ask() for _ in range(min(batch, budget - start))]
            scores = [evaluate({k: t.suggest_float(k, *bounds) for k, bounds in space.items()})
                      for t in trials]
            for trial, score in zip(trials, scores):
                study.tell(trial, score)
    else:
        hp.minimize(evaluate, space, method=method, seed=seed, max_evals=budget,
                    population_size=batch)


def run(task, method, batch, seed, checkpoints):
    model = Diabetes() if task == "diabetes" else None
    space = {f"x{i}": (0.0, 1.0) for i in range(2 if model else 5)}
    seen, rows, errors = set(), [], []
    calls, best, winner = 0, float("inf"), None
    start = perf_counter()

    def evaluate(point):
        nonlocal calls, best, winner
        config = {} if point is None else decode(task, point)
        calls += 1
        seen.add(tuple(config.items()))
        try:
            score = model.validate(config) if model else numerical(task, config)
            if not isfinite(score):
                raise ValueError("nonfinite objective")
        except Exception as exc:
            errors.append(type(exc).__name__)
            score = float("inf")
        if score < best:
            best, winner = score, config
        if calls in checkpoints:
            rows.append(dict(task=task, method=method, batch=batch, seed=seed,
                             calls=calls, unique=len(seen), best=best, test="",
                             fits=model.fits if model else 0, errors=len(errors),
                             reasons="|".join(errors), seconds=perf_counter() - start,
                             refit_seconds=""))
        return score

    search(method, batch, seed, space, checkpoints[-1], evaluate)
    if calls != checkpoints[-1] or winner is None:
        raise RuntimeError(f"Incomplete run {task} {method} {seed}: {calls}, {errors}")
    if model:
        refit_start = perf_counter()
        rows[-1]["test"] = model.test(winner)
        rows[-1]["fits"] = model.fits
        rows[-1]["refit_seconds"] = perf_counter() - refit_start
    return rows


def suite():
    for task in ("sphere", "rastrigin", "diabetes"):
        print(task, flush=True)
        if task == "diabetes":
            yield from run(task, "default", 1, 0, (1,))
        for seed in range(5 if task == "diabetes" else 20):
            for method, batch in METHODS:
                yield from run(task, method, batch, seed, (20,) if task == "diabetes" else CHECKPOINTS)


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=1):
        rows = list(suite())
    with (ROOT / "runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    from .report import main as summarize
    summarize()


if __name__ == "__main__":
    main()
