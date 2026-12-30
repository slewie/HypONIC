"""Outer and inner participant assignments and the fixed fallback rule."""

import numpy as np

from ..model import require
from ..stability.design import PEOPLE

PANELS = range(28)
STRATEGIES = ("Grouped", "Repeated", "LOSO", "Conservative")
TASKS = (("Grid", 1),) + tuple(
    (m, d) for m in ("Random", "ACO", "GWO") for d in (10, 50)
)


def design(panel):
    require(panel in PANELS, "Unknown panel")
    wave, i = divmod(panel, 7)
    if wave == 3:
        wave = 4  # Seed 3 repeated a six-person panel from seed 2.
    triples = np.random.default_rng([24005, wave]).permutation(PEOPLE).reshape(7, 3)
    outer = tuple(sorted(triples[[i, (i + 1) % 7]].ravel().tolist()))
    dev = tuple(sorted(set(PEOPLE) - set(outer)))
    groups = []
    for repeat in range(5):
        rng = np.random.default_rng([24006, panel, repeat])
        while True:
            new = [tuple(g.tolist()) for g in rng.permutation(dev).reshape(3, 5)]
            if not set(map(frozenset, new)).intersection(map(frozenset, groups)):
                break
        groups.extend(new)
    return dev, outer, groups + [(p,) for p in dev]


def allow(candidate, incumbent):
    delta = np.subtract(incumbent["folds"], candidate["folds"]).reshape(5, 3)
    people = np.subtract(incumbent["people"], candidate["people"])
    require(
        people.shape == (15,)
        and np.isfinite(people).all()
        and np.isfinite(delta).all(),
        "Invalid validation evidence",
    )
    return bool(
        delta.mean() >= 0.01 * np.mean(incumbent["folds"])
        and sum(people > 0) >= 10
        and sum(delta.mean(1) > 0) >= 4
    )
