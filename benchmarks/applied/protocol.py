"""Predeclared M15 design. No data access or optimization on import."""

from dataclasses import dataclass

import numpy as np

ARCHIVE = "applied-v1"
VERSION = "applied-v2"
BATCH = 10
BUDGET = 60
METHODS = ("ACO", "GWO", "Random", "Local", "TPE", "DE")
CANDIDATES = ("ACO", "GWO")
SIZES = (48, 72, 96, 120)
PILOT_LIMIT = 1200  # elapsed seconds per task
MAIN_LIMIT = {"digits": 14400, "diabetes": 3600}
SECONDARY = (20, 120, 60, 60)  # short, long, translated, live deadline


@dataclass(frozen=True)
class Task:
    name: str
    bounds: tuple
    manual: tuple
    threshold: float
    seed: int

    @property
    def keys(self):
        return ("C", "gamma", "epsilon")[: len(self.bounds)]

    def decode(self, point, shift=0):
        x = np.asarray(point)
        if (
            x.shape != (len(self.bounds),)
            or x.dtype.kind not in "iuf"
            or not np.all((x >= shift - 1) & (x <= shift + 1))
        ):
            raise ValueError("Invalid coordinates")
        lo, hi = np.asarray(self.bounds).T
        values = 10.0 ** (lo + (x.astype(float) - shift + 1) * (hi - lo) / 2)
        return dict(zip(self.keys, values.tolist()))

    def controls(self):
        return {"default": {}, "manual": dict(zip(self.keys, self.manual))}


TASKS = (
    Task("digits", ((-1, 3), (-4, -1)), (10, 1 / 64), 2 / 360, 150100),
    Task("diabetes", ((-1, 3), (-4, 0), (-2, 1)), (100, 0.1, 1), 1.0, 150200),
)


def schedule(task, n=6, *, pilot=True, version=VERSION):
    """Latin squares with reproducible row order, reversed in alternate blocks."""
    if n not in ((6,) if pilot else SIZES):
        raise ValueError("Unexpected number of starts")
    if version not in (ARCHIVE, VERSION):
        raise ValueError("Unknown protocol")
    base = task.seed * 100 + (0 if pilot else 1000)
    if version == VERSION:
        base += 2000
    rng = np.random.default_rng(base + 500)
    for block in range(n // 6):
        order = list(rng.permutation(len(METHODS)))
        if block % 2:
            order.reverse()
        for row in range(6):
            seed = base + block * 6 + row
            for index in order[row:] + order[:row]:
                yield seed, METHODS[index]
