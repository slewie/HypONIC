"""Matched initial populations, serial batched search and separate controls."""

from math import fsum
from time import perf_counter

import numpy as np
from scipy.optimize import differential_evolution, minimize

import hyponic as hp
from benchmarks.applied.adapters import _local, _tpe
from .model import require

METHODS = ("ACO", "GWO", "Random", "TPE", "Local", "DE")
BUDGET = 120


def population(pair, d):
    wide = np.zeros((10, 50))
    wide[1:] = np.random.default_rng([24002, pair]).uniform(-1, 1, (9, 50))
    return wide[:, :: 50 // d].copy()


def schedule(pair):
    for d in (10, 50) if pair % 2 == 0 else (50, 10):
        for method in METHODS[pair:] + METHODS[:pair]:
            yield method, d


def probes():
    rng = np.random.default_rng(24003)
    for base in [np.zeros(50), *rng.uniform(-1, 1, (3, 50))]:
        yield base
        for i in range(50):
            x = base.copy()
            x[i] += 0.1 if base[i] <= 0 else -0.1
            yield x


def optimize(method, d, pair, call):
    init = population(pair, d)
    key = int(
        np.random.SeedSequence([24004, pair, d, METHODS.index(method)]).generate_state(
            1
        )[0]
    )
    if method == "TPE":
        _tpe(init, (-1.0, 1.0), BUDGET, call, key)
    elif method == "DE":
        result = differential_evolution(
            call,
            [(-1.0, 1.0)] * d,
            init=init,
            strategy="best1bin",
            maxiter=BUDGET // 10 - 1,
            updating="deferred",
            workers=1,
            polish=False,
            tol=0,
            atol=0,
            seed=np.random.default_rng(key),
        )
        require(result.nfev == BUDGET, "Short DE run")
        return result.fun
    elif method == "Local":
        _local(init, (-1.0, 1.0), BUDGET, call, tuple)
    else:

        class Seeded(getattr(hp, method)):
            def _create_population(self):
                if self.n_evals == 0:
                    return init.copy()
                return super()._create_population()

        solver = Seeded(epoch=BUDGET, population_size=10, seed=key, max_evals=BUDGET)
        _, score = solver.solve(
            dict(fit_func=call, minmax="min", lb=[-1.0] * d, ub=[1.0] * d)
        )
        require(
            solver.n_evals == BUDGET and not solver.n_failures, "Incomplete optimizer"
        )
        return score


class LimitReached(Exception):
    pass


def run(method, d, pair, folds, log):
    start = perf_counter()
    first = len(log)
    derivative = method == "LBFGSB"
    cap = {"Sensitivity": 204, "Grid": 9}.get(method, BUDGET)
    status = "complete"

    def call(x):
        if len(log) - first >= cap:
            raise LimitReached
        point = np.asarray(x, dtype=float)
        require(point.shape == (d,) and np.all(abs(point) <= 1), "Invalid point")
        row = dict(x=point.tolist(), folds=[])
        log.append(row)
        grad = np.zeros(d)
        for f in folds:
            result = f.evaluate(point, derivative)
            if derivative:
                result, delta = result
                grad += delta / len(folds)
            require(np.isfinite(result), "Nonfinite objective")
            row["folds"].append(result)
        score = fsum(row["folds"]) / len(folds)
        if derivative:
            require(np.isfinite(grad).all(), "Nonfinite gradient")
            row["grad"] = grad.tolist()
            return score, grad
        return score

    reported = None
    if derivative:
        try:
            result = minimize(
                call,
                np.zeros(d),
                jac=True,
                method="L-BFGS-B",
                bounds=[(-1.0, 1.0)] * d,
                options=dict(maxfun=BUDGET, ftol=1e-12, gtol=1e-8),
            )
            require(result.nfev == len(log) - first, "Gradient count")
            status = str(result.message)
        except LimitReached:
            status = "call cap"
    elif method == "Grid":
        for x in np.linspace(-1, 1, 9):
            call([x])
    elif method == "Sensitivity":
        for point in probes():
            call(point)
    else:
        reported = optimize(method, d, pair, call)
    rows = log[first:]
    require(len(rows) == cap or (derivative and 0 < len(rows) <= cap), "Incomplete run")
    if method in METHODS:
        points = np.array([r["x"] for r in rows[:10]])
        require(
            points.tobytes() == population(pair, d).tobytes(), "Initial points differ"
        )
    losses = [fsum(r["folds"]) / len(folds) for r in rows]
    if reported is not None:
        require(reported == min(losses), "Returned score mismatch")
    best = int(np.argmin(losses))
    return dict(
        method=method,
        d=d,
        pair=pair,
        first=first,
        n=len(rows),
        index=first + best,
        cv=losses[best],
        status=status,
        seconds=perf_counter() - start,
    )
