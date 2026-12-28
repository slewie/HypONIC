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
    """Historical v1 rule, for reproducing the frozen tables only."""
    return {
        r["n"]
        for r in rows
        if r["effect"] == 2
        and r["extra"] == 0
        and min(r["reject"], r["precise"], r["exact"]) >= 0.8
    }


def practical_probability(n, ties, win=0.75, useful_share=1.0):
    """Exact probability of passing both the sign and median gates.

    The lower order statistic clears delta iff at least n-cutoff observations
    strictly exceed delta. So many wins also reject at the first Holm cutoff,
    even if every remaining observation is a loss instead of a tie.
    """
    if n not in SIZES or not all(0 <= p <= 1 for p in (ties, win, useful_share)):
        raise ValueError("Invalid design")
    required = n - int(cutoffs(n)[n])
    return float(binom.sf(required - 1, n, (1 - ties) * win * useful_share))


def practical_scenarios(task, method, differences):
    """Joint sign, magnitude and ties under explicit planning distributions."""
    ties = differences.count(0) / len(differences)
    for n in SIZES:
        for case, mass, share in (
            ("pilot ties", ties, 1.0),
            ("useful median", 0.0, 1.0),
            ("half tied", 0.5, 1.0),
            ("small wins", 0.0, 0.0),
        ):
            success = practical_probability(n, mass, useful_share=share)
            yield dict(
                task=task.name,
                method=method,
                n=n,
                case=case,
                ties=mass,
                sign=power(n, mass),
                above=(1 - mass) * 0.75 * share,
                useful=success,
                withhold=1 - success,
            )


def practical_sizes(rows):
    """Require useful-median power AND feasibility at the observed tie rate."""
    by_case = {(r["n"], r["case"]): r for r in rows}
    return {
        n
        for n in SIZES
        if all(
            by_case[n, case][metric] >= threshold
            for case, metric, threshold in (
                ("pilot ties", "useful", 0.8),
                ("useful median", "useful", 0.8),
                ("half tied", "withhold", 0.95),
                ("small wins", "withhold", 0.95),
            )
        )
    }
