"""Pilot adapters for serial evaluation with one feedback round per batch."""

from math import inf, isfinite
from time import perf_counter

import numpy as np
import optuna
from scipy.optimize import differential_evolution

import hyponic as hp

from .protocol import ARCHIVE, VERSION, BATCH, BUDGET, METHODS


def population(task, seed, shift):
    return np.random.default_rng(seed).uniform(
        shift - 1, shift + 1, (BATCH, len(task.keys))
    )


def stream(seed, method):
    return int(
        np.random.SeedSequence([seed, METHODS.index(method), 15]).generate_state(1)[0]
    )


def winner(rows):
    return min(
        (r for r in rows if r["score"] is not None),
        key=lambda r: r["score"],
        default=None,
    )


class NoStart(Exception):
    """The entire initial population failed."""


def _local_v1(initial, bounds, budget, call):
    center = initial[0]
    best = inf
    radius = 0.5
    for start in range(0, budget, BATCH):
        n = min(BATCH, budget - start)
        if start == 0:
            points = initial
        else:
            points = np.tile(center, (n, 1))
            dim = len(center)
            for i, point in enumerate(points):
                step = radius / (2 ** (i // (2 * dim)))
                point[(i // 2) % dim] += step if i % 2 == 0 else -step
            points = np.clip(points, *bounds)
        scores = [call(p) for p in points]
        i = int(np.argmin(scores))
        if scores[i] < best:
            center, best = points[i].copy(), scores[i]
        else:
            radius /= 2


def _local(initial, bounds, budget, call, key):
    """Continue an unfinished coordinate sweep when the center stays put."""
    seen = {key(x) for x in initial}
    scores = [call(x) for x in initial]
    best = min(scores)
    center = initial[scores.index(best)]
    dim = len(center)
    cursor = first_axis = 0
    for start in range(BATCH, budget, BATCH):
        points = []
        while len(points) < min(BATCH, budget - start):
            sweep, slot = divmod(cursor, 2 * dim)
            # Refill with intermediate scales before further halvings round
            # to the center, e.g. on a long plateau at a corner of the box.
            grid, level = divmod(sweep, 40)
            if grid > budget:
                raise ValueError("No unused local coordinates")
            step = 0.5 ** (level + 1) / (2 * grid + 1)
            x = center.copy()
            axis = (first_axis + slot // 2) % dim
            x[axis] = np.clip(x[axis] + (step if slot % 2 == 0 else -step), *bounds)
            cursor += 1
            token = key(x)
            if token not in seen:
                seen.add(token)
                points.append(x)
        scores = [call(x) for x in points]
        if min(scores) < best:
            best = min(scores)
            center = points[scores.index(best)]
            first_axis = (first_axis + 1) % dim
            cursor = 0


def _tpe(initial, bounds, budget, call, seed):
    sampler = optuna.samplers.TPESampler(
        seed=seed, n_startup_trials=BATCH, multivariate=True, constant_liar=True
    )
    study = optuna.create_study(sampler=sampler, direction="minimize")
    keys = [f"x{i}" for i in range(initial.shape[1])]
    for x in initial:
        study.enqueue_trial(dict(zip(keys, x.tolist())))
    for start in range(0, budget, BATCH):
        trials = [study.ask() for _ in range(min(BATCH, budget - start))]
        points = [[t.suggest_float(k, *bounds) for k in keys] for t in trials]
        if [t.number for t in trials] != list(range(start, start + len(trials))):
            raise ValueError("Unexpected TPE trial order")
        scores = [call(p) for p in points]
        for trial, score in zip(trials, scores):
            if isfinite(score):
                study.tell(trial, score)
            else:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)


def search(
    task,
    method,
    seed,
    evaluate,
    *,
    budget=BUDGET,
    shift=0,
    record=None,
    version=VERSION,
):
    """evaluate(params) returns a score (None on failure) and fold receipts."""
    if type(budget) is not int or budget < BATCH or (method == "DE" and budget % BATCH):
        raise ValueError("Unsupported budget")
    if version not in (ARCHIVE, VERSION):
        raise ValueError("Unknown version")
    start = perf_counter()
    tail = stream(seed, method)
    initial = population(task, seed, shift)
    bounds = (shift - 1, shift + 1)
    rows = []
    successful = 0
    status = "complete"
    solver = None

    def call(x):
        nonlocal successful
        index = len(rows)
        if index >= budget:
            raise ValueError("Extra call")
        if index < BATCH and not np.allclose(x, initial[index], rtol=0, atol=1e-14):
            raise ValueError("Different initial population")
        if index % BATCH == 0:
            feedback = successful
        else:
            feedback = rows[-1]["feedback"]
        params = task.decode(x, shift)
        before = perf_counter()
        observation = evaluate(params)
        end = perf_counter()
        score = observation["score"]
        if observation["params"] != params or (
            score is not None and not isfinite(score)
        ):
            raise ValueError("Invalid observation")
        ready = (
            method != "Random"
            and index >= BATCH
            and (method != "TPE" or feedback >= BATCH)
        )
        row = dict(
            id=index + 1,
            batch=index // BATCH,
            point=np.asarray(x).tolist(),
            feedback=feedback,
            seconds=end - before,
            elapsed=end - start,
            **observation,
        )
        row["adaptive" if version == ARCHIVE else "feedback_ready"] = ready
        rows.append(row)
        if record is not None:
            record(row)
        successful += int(score is not None)
        if len(rows) == BATCH:
            if not successful:
                raise NoStart
            if solver is not None:
                solver.rng = np.random.default_rng(tail)
        return inf if score is None else score

    try:
        if method == "Local" and version == ARCHIVE:
            _local_v1(initial, bounds, budget, call)
        elif method == "Local":
            _local(
                initial,
                bounds,
                budget,
                call,
                lambda x: tuple(task.decode(x, shift).values()),
            )
        elif method == "TPE":
            _tpe(initial, bounds, budget, call, tail)
        elif method == "DE":
            result = differential_evolution(
                call,
                [bounds] * len(task.keys),
                strategy="best1bin",
                init=initial,
                maxiter=budget // BATCH - 1,
                updating="deferred",
                workers=1,
                tol=0,
                atol=0,
                polish=False,
                seed=np.random.default_rng(tail),
            )
            if result.nfev != len(rows) or result.fun != winner(rows)["score"]:
                raise ValueError("DE accounting mismatch")
            if len(rows) < budget:
                status = "converged"
        else:
            cls = {"ACO": hp.ACO, "GWO": hp.GWO, "Random": hp.Random}[method]
            solver = cls(
                epoch=budget, population_size=BATCH, seed=seed, max_evals=budget
            )
            lo, hi = bounds
            point, score = solver.solve(
                dict(
                    fit_func=call,
                    minmax="min",
                    lb=[lo] * len(task.keys),
                    ub=[hi] * len(task.keys),
                )
            )
            best = winner(rows)
            if (
                solver.n_evals != len(rows)
                or solver.n_failures != len(rows) - successful
                or score != best["score"]
                or not np.array_equal(point, best["point"])
            ):
                raise ValueError("Native solver accounting mismatch")
    except NoStart:
        status = "no_start"
    if status == "complete" and len(rows) != budget:
        raise ValueError("Incomplete trajectory")
    best = winner(rows)
    return dict(
        method=method,
        seed=seed,
        tail=tail,
        shift=shift,
        budget=budget,
        rows=rows,
        status=status,
        winner=best["id"] if best else None,
        seconds=perf_counter() - start,
    )


def feedback_probe(task):
    """Reverse only the synthetic initial ranks and count changed proposals."""

    def trace(method, direction, fail=False):
        i = 0

        def fake(params):
            nonlocal i
            i += 1
            score = direction * i if i <= BATCH else i
            if fail and i == 1:
                score = None
            return dict(params=params, score=score, folds=[])

        run = search(task, method, 1515, fake, budget=2 * BATCH)
        return [r["point"] for r in run["rows"]]

    def changes(method, fail=False):
        a, b = trace(method, 1, fail), trace(method, -1, fail)
        if a[:BATCH] != b[:BATCH] or len(a) != 2 * BATCH or len(b) != 2 * BATCH:
            raise ValueError("Invalid probe batches")
        return sum(x != y for x, y in zip(a[BATCH:], b[BATCH:]))

    changed = {m: changes(m) for m in METHODS}
    changed["TPE with one FAIL"] = changes("TPE", True)
    check_probe(changed)
    return changed


def check_probe(changed):
    controls = {"Random", "TPE with one FAIL"}
    if set(changed) != set(METHODS) | controls:
        raise ValueError("Incomplete feedback probe")
    for method, n in changed.items():
        if (
            type(n) is not int
            or not 0 <= n <= BATCH
            or (n == 0) != (method in controls)
        ):
            raise ValueError(f"Unexpected response to reversed feedback for {method}")
