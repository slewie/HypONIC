"""FP64 batch IWPSO prototype. No model selection, journal or scalar callbacks."""

from typing import NamedTuple

import numpy as np


class State(NamedTuple):
    coords: object
    velocities: object
    p_best_coords: object
    p_best: object
    g_best_coords: object
    g_best: object
    failures: object


class Result(NamedTuple):
    position: np.ndarray
    score: float
    evaluations: int
    failures: int


def motion(state, random_pair, n, xp):
    x = state.coords[:n]
    v = (
        0.8 * state.velocities[:n]
        + 0.5 * random_pair[0] * (state.p_best_coords[:n] - x)
        + 0.5 * random_pair[1] * (state.g_best_coords - x)
    )
    state.velocities[:n] = v
    state.coords[:n] = xp.clip(x + v, -1.0, 1.0)
    return state.coords[:n]


def records(x, v, values, previous, xp):
    valid = xp.isfinite(values)
    failures = (~valid).sum()
    scores = xp.where(valid, values, float("inf"))
    # Gather a length-one vector. Indexing with a scalar tensor can force a sync.
    i = xp.argmin(scores).reshape(1)
    best = scores[i][0]
    position = x[i][0]
    if previous is None:
        personal = x.copy() if xp is np else x.clone()
        return State(x, v, personal, scores, position, best, failures)
    n = len(scores)
    p, fitness = previous.p_best_coords, previous.p_best
    better = scores < fitness[:n]
    p[:n] = xp.where(better[:, None], x[:n], p[:n])
    fitness[:n] = xp.where(better, scores, fitness[:n])
    improved = best < previous.g_best
    return State(
        x,
        v,
        p,
        fitness,
        xp.where(improved, position, previous.g_best_coords),
        xp.where(improved, best, previous.g_best),
        previous.failures + failures,
    )


def sphere(x):
    return (x * x).mean(1)


class Draws:
    """One local generator per search. A tape supplies shared inputs in tests."""

    def __init__(self, xp, seed, tape=None):
        self.xp = xp
        self.tape = iter(tape) if tape is not None else None
        self.rng = (
            np.random.default_rng(seed)
            if xp is np
            else xp.Generator(device="cuda").manual_seed(seed)
        )

    def uniform(self, shape, lo, hi):
        if self.tape is not None:
            row = next(self.tape)
            if row.shape != shape:
                raise ValueError("Unexpected draw shape")
            if self.xp is np:
                return row.copy()
            return self.xp.tensor(row, device="cuda", dtype=self.xp.float64)
        if self.xp is np:
            return self.rng.uniform(lo, hi, shape)
        return self.xp.empty(shape, device="cuda", dtype=self.xp.float64).uniform_(
            lo, hi, generator=self.rng
        )


def optimize(
    size,
    budget,
    seed,
    objective=sphere,
    *,
    xp=np,
    tape=None,
    move=motion,
    update=records,
    mark=None,
    observe=None,
):
    """Minimize a batch objective. An observer must copy any state it retains."""
    p, d = size
    if any(type(n) is not int or n < 1 for n in (p, d, budget)):
        raise ValueError("Positive integer size and budget required")
    draws = Draws(xp, seed, tape)
    shape = (min(p, budget), d)
    x = draws.uniform(shape, -1.0, 1.0)
    v = draws.uniform(shape, -2.0, 2.0)
    if mark:
        mark("rng")
    used = 0
    state = None
    while used < budget:
        n = min(p, budget - used)
        if state is not None:
            pair = draws.uniform((2,), 0.0, 1.0)
            if mark:
                mark("rng")
            move(state, pair, n, xp)
            if mark:
                mark("motion")
        values = objective(x[:n])
        if values.shape != (n,) or values.dtype != x.dtype:
            raise ValueError("Expected one FP64 score per row")
        if mark:
            mark("objective")
        state = update(x, v, values, state, xp)
        if mark:
            mark("records")
        if not used:
            if not bool(xp.isfinite(state.g_best)):
                raise ValueError("No finite objective value in the initial population")
            if mark:
                mark("sync")
        used += n
        if observe:
            observe(used, state)
    point = (
        state.g_best_coords.copy() if xp is np else state.g_best_coords.cpu().numpy()
    )
    result = Result(point, state.g_best.item(), used, state.failures.item())
    if mark:
        mark("result")
    return result
