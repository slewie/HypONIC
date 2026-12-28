"""Planning sensitivity only. No tests on pilot rankings."""

from functools import lru_cache

import numpy as np
from scipy.stats import binom

from .protocol import SIZES

ALPHA = 0.05 / 4
REPEATS = 10000


@lru_cache(None)
def cutoffs(n):
    """Largest minority count rejected for each number of non-ties (-1 if none)."""
    k = np.arange(n + 1)
    limit = binom.ppf(ALPHA / 2, k, 0.5).astype(int)
    return limit - (binom.cdf(limit, k, 0.5) > ALPHA / 2)


def power(n, ties, win=0.75):
    k = np.arange(n + 1)
    limit = cutoffs(n)
    tails = binom.cdf(limit, k, win) + binom.sf(k - limit - 1, k, win)
    return float(binom.pmf(k, n, 1 - ties) @ tails)


def summarize(samples, threshold):
    n = samples.shape[1]
    wins = (samples > 0).sum(axis=1)
    losses = (samples < 0).sum(axis=1)
    reject = np.minimum(wins, losses) <= cutoffs(n)[wins + losses]
    idx = int(cutoffs(n)[n]) + 1
    if not idx:
        raise ValueError("Unbounded median interval")
    ordered = np.partition(samples, [idx - 1, n - idx], axis=1)
    low, high = ordered[:, idx - 1], ordered[:, n - idx]
    return dict(
        reject=float(reject.mean()),
        precise=float(((high - low) <= 2 * threshold).mean()),
        useful=float((reject & (low > threshold)).mean()),
    )


def scenarios(task, method, differences):
    delta = task.threshold
    sd = max(float(np.std(differences, ddof=1)), delta / 2)
    ties = differences.count(0) / len(differences)
    for n in SIZES:
        rng = np.random.default_rng([task.seed, int(method == "GWO"), n, 4])
        noise = rng.normal(0, sd, (REPEATS, n))
        uniform = rng.random(noise.shape)
        exact = power(n, ties)
        for effect in (0, 0.5, 1, 2):
            values = noise + effect * delta
            if task.name == "digits":
                values = np.rint(values * 360) / 360
            for extra in (0, 0.25, 0.5):
                outcome = summarize(np.where(uniform < extra, 0, values), delta)
                yield dict(
                    task=task.name,
                    method=method,
                    sd=sd,
                    n=n,
                    ties=ties,
                    exact=exact,
                    effect=effect,
                    extra=extra,
                    **outcome,
                )


def eligible(rows):
    return {
        r["n"]
        for r in rows
        if r["effect"] == 2
        and r["extra"] == 0
        and min(r["reject"], r["precise"], r["exact"]) >= 0.8
    }
