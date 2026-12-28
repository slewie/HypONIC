"""Fixed paired instances, independent of solver and requested horizon."""

from itertools import product

import numpy as np

DIMS = (5, 10, 20, 50)
SHAPES = ("smooth", "rippled")
AXES = ("aligned", "rotated")
BUDGETS = (20, 60, 120, 240)
PRIMARY = 120
METHODS = ("Random", "TPE", "ACO", "GWO", "PSO", "IWPSO", "GA", "Local")
EXTRAS = ("Hybrid", "Near", "Far")
CELLS = tuple(product(SHAPES, AXES, DIMS))
PAIRS = range(20)
PILOT = [(SHAPES[i], AXES[i], d, 100 + i) for i, d in enumerate((5, 50))]


def seed(d, pair, stream):
    return int(np.random.SeedSequence([15501, d, pair, stream]).generate_state(1)[0])


def landscape(shape, axes, d, pair, source=None):
    rng = np.random.default_rng(seed(d, pair, 0))
    target = rng.uniform(-0.7, 0.7, d)
    if source == "Near":
        target += rng.uniform(-0.1, 0.1, d)
    elif source == "Far":
        target = -target
    elif source is not None:
        raise ValueError(source)
    matrix = np.eye(d)
    if axes == "rotated":
        draw = np.random.default_rng(seed(d, pair, 1)).normal(size=(d, d))
        matrix, _ = np.linalg.qr(draw)
    weights = np.geomspace(1, 100, d)
    weights /= weights.sum()

    def loss(point):
        z = matrix @ (point - target)
        value = z * z
        if shape == "rippled":
            value += 0.1 * (1 - np.cos(10 * np.pi * z))
        return float(weights @ value)

    return target, loss
