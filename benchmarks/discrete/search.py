"""One ask/tell protocol for replay and uncached measurements."""

import math
import random
from itertools import product
from time import perf_counter

import optuna

from hyponic import Measurement, Space, Study, Trial
from hyponic.finite import Domain

METHODS = (
    "random",
    "ga",
    "pso",
    "iwpso",
    "tpe1",
    "tpe",
    "local",
    "discrete_ga",
    "memetic",
)
ABLATIONS = ("rank_ga", "no_cross", "no_mutation", "balanced", "fixed", "uniform")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def axes(shape):
    return {f"x{i}": range(n) for i, n in enumerate(shape)}


def point(space, index):
    params = {}
    for k in reversed(space):
        index, digit = divmod(index, len(space[k]))
        params[k] = digit
    if index:
        raise ValueError("ID outside search grid")
    return {k: params[k] for k in space}


def index(space, params):
    p = 0
    for k, axis in space.items():
        p = p * len(axis) + params[k]
    return p


class TPE:
    """Reject unsent duplicates and register the replacement under its own ID."""

    def __init__(self, space, seed, batch, unique):
        self.domain = Domain(Space(space), seed)
        self.space = space
        self.unique = unique
        self.study = optuna.create_study(
            sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=batch)
        )

    def _ask(self, params):
        if params is not None:
            self.study.enqueue_trial(params)
        trial = self.study.ask()
        for k, axis in self.space.items():
            trial.suggest_int(k, 0, len(axis) - 1)
        return trial

    def ask(self, initial=None):
        t = self._ask(initial)
        p = self.domain.point(t.params)
        duplicate = self.unique and p in self.domain.seen
        if duplicate:
            self.study.tell(t, state=optuna.trial.TrialState.FAIL)
            p = self.domain.draw(self.domain.seen)
            t = self._ask(dict(zip(self.space, p)))
            if self.domain.point(t.params) != p:
                raise RuntimeError("TPE replacement differs")
        self.domain.seen.add(p)
        return t, duplicate


def start(shape, seed, batch, balanced=False):
    rng = random.Random(3107 + seed)
    if not balanced:
        return rng.sample(range(math.prod(shape)), batch)
    space = axes(shape)
    columns = []
    for n in shape:
        values = []
        while len(values) < batch:
            values.extend(rng.sample(range(n), n))
        columns.append(values[:batch])
    return [index(space, dict(zip(space, v))) for v in zip(*columns)]


def walk(
    shape,
    seed,
    method,
    unique,
    budget,
    batch,
    evaluate,
    *,
    constrained=False,
    trace=None,
):
    """evaluate(ID) returns objective, positive excess (or zero), and attempt seconds."""
    begin = perf_counter()
    space = axes(shape)
    size = math.prod(shape)
    if not 0 < batch <= size or budget > size and unique:
        raise ValueError("Invalid budget")
    first = start(shape, seed, batch, method == "balanced")
    initial = [point(space, p) for p in first]
    raw = method == "fixed"
    constraints = constrained and not raw
    tpe = method in ("tpe", "tpe1")
    width = 1 if method == "tpe1" else batch
    if tpe:
        proposer = TPE(space, seed, batch, unique)
    else:
        algorithm = {
            "no_cross": "discrete_ga",
            "no_mutation": "discrete_ga",
            "balanced": "local",
            "startup": "local",
            "fixed": "local",
            "uniform": "random",
        }.get(method, method)
        options = {
            "no_cross": dict(crossover=False),
            "no_mutation": dict(mutation=0),
            "startup": dict(startup="balanced"),
        }.get(method, {})
        proposer = Study(
            space,
            method=algorithm,
            initial=() if method == "startup" else initial,
            max_evals=budget,
            population_size=batch,
            limits=(0,) if constraints else (),
            seed=seed,
            unique=unique or algorithm == "random",
            **options,
        )
    ids, clocks, repairs, observed = [], [], [], []
    cost = work = 0.0
    while len(ids) < budget:
        count = min(width, budget - len(ids))
        if tpe:
            pairs = [
                proposer.ask(initial[i] if i < batch else None)
                for i in range(len(ids), len(ids) + count)
            ]
        else:
            before = proposer.rejected_children if trace else 0
            trials = proposer.ask(count)
            if trace:
                trace(trials, proposer.rejected_children - before)
            pairs = [(t, t.source == "duplicate") for t in trials]
        if len(pairs) != count:
            raise RuntimeError("Unexpected exhaustion")
        outcomes = []
        for trial, repaired in pairs:
            p = index(space, trial.params)
            if repaired:
                repairs.append(len(ids))
            ids.append(p)
            t0 = perf_counter()
            value, excess, seconds = evaluate(p)
            work += perf_counter() - t0
            cost += seconds
            observed.append((value, excess))
            outcomes.append((trial, value, excess))
        for t, value, excess in outcomes:
            if value is None:
                if tpe:
                    proposer.study.tell(t, state=optuna.trial.TrialState.FAIL)
                else:
                    proposer.tell(t.id, status="failed")
            else:
                if raw and excess > 0:
                    value = 30000.0
                values = (excess,) if constraints else ()
                if tpe:
                    proposer.study.tell(
                        t,
                        Trial(
                            0,
                            {},
                            0,
                            value=value,
                            constraints=values,
                            violation=excess if constraints else None,
                        ).feedback,
                    )
                else:
                    proposer.tell(t.id, Measurement(value, 0, values))
        clocks.extend([round((perf_counter() - begin - work) * 1e6)] * count)
    return dict(
        method=method,
        seed=seed,
        unique=unique,
        ids=ids,
        repairs=repairs,
        width=width,
        cpu_us=clocks,
        seconds=round(cost, 6),
        observed=observed,
    )


def check_repairs(row, batch):
    positions = row["repairs"]
    if (
        not isinstance(positions, list)
        or any(type(i) is not int or not 0 <= i < len(row["ids"]) for i in positions)
        or sorted(set(positions)) != positions
    ):
        raise ValueError("Invalid replacement positions")
    if positions and (
        not row["unique"]
        and row["method"] != "random"
        or positions[0] < batch
        and row["method"] != "balanced"
    ):
        raise ValueError("Unexpected replacement")


def best(row, n):
    candidates = [
        (v, i)
        for i, (v, x) in enumerate(row["observed"][:n])
        if v is not None and x <= 0
    ]
    return row["ids"][min(candidates)[1]] if candidates else None


def matrix(seeds, methods=METHODS):
    return product(seeds, (False, True), methods)
