"""Paired group estimates and a separate diagnostic for optimizer randomness."""

import numpy as np


def group_means(groups, values, draws):
    """Resample whole groups with equal probability, keeping question weights."""
    labels, inverse = np.unique(groups, return_inverse=True)
    totals = np.zeros((len(labels), *values.shape[1:]))
    np.add.at(totals, inverse, values)
    sizes = np.bincount(inverse)
    rng = np.random.default_rng(42)
    flat = totals.reshape(len(labels), -1)
    for start in range(0, draws, 100):
        indices = rng.integers(len(labels), size=(min(100, draws - start), len(labels)))
        weights = np.stack(
            [np.bincount(sample, minlength=len(labels)) for sample in indices]
        )
        means = (weights @ flat) / (weights @ sizes)[:, None]
        yield means.reshape(len(weights), *values.shape[1:])


def paired_intervals(groups, differences, draws=2000):
    """Question-level differences averaged over the fixed search seeds."""
    boot = np.vstack(list(group_means(groups, differences, draws)))
    return np.percentile(boot, [2.5, 97.5], axis=0).T


def seed_intervals(groups, values, draws=12000):
    """Input axes are question, metric, method in the pair, and search seed.

    Each seed draw is shared across all questions, budgets and metrics.
    Compare matching the seed numbers with drawing them independently.
    """
    if values.ndim != 4 or values.shape[2] != 2 or not values.shape[3]:
        raise ValueError("Expected two methods with nonempty seed samples")
    seeds = values.shape[3]
    rng = np.random.default_rng(2030)
    paired, independent = [], []
    for means in group_means(groups, values, draws):
        indices = rng.integers(seeds, size=(len(means), 1, 2, seeds))
        for samples, pick in ((paired, indices[:, :, :1]), (independent, indices)):
            sampled = np.take_along_axis(means, pick, axis=3).mean(axis=3)
            samples.append(sampled[:, :, 0] - sampled[:, :, 1])
    return tuple(
        np.percentile(np.vstack(samples), [2.5, 97.5], axis=0).T
        for samples in (paired, independent)
    )
