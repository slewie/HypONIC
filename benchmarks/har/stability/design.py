"""Overlapping outer panels balanced for participant exposure."""

from itertools import chain

import numpy as np

from ..model import DEV, GROUPS, TRANSFER, require

PEOPLE = tuple(sorted(DEV + TRANSFER))
PANELS = 14
ORIGINAL = PANELS


def layout(panel, version):
    require(0 <= panel <= ORIGINAL and version in (0, 1), "Split index")
    if panel == ORIGINAL:
        if version == 0:
            return GROUPS, TRANSFER
        test = TRANSFER
    else:
        wave, i = divmod(panel, 7)
        perm = np.random.default_rng([24005, wave]).permutation(PEOPLE).reshape(7, 3)
        test = tuple(sorted(perm[[i, (i + 1) % 7]].ravel().tolist()))
    dev = sorted(set(PEOPLE) - set(test))
    rng = np.random.default_rng([24006, panel, version])
    previous = {frozenset(g) for g in layout(panel, 0)[0]} if version else set()
    while True:
        groups = tuple(tuple(g.tolist()) for g in rng.permutation(dev).reshape(3, 5))
        if not previous.intersection(map(frozenset, groups)):
            break
    return groups, test


def subjects(groups):
    return tuple(sorted(chain.from_iterable(groups)))
