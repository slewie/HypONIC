"""Frozen before parity, timing and holdout scoring. Times in milliseconds."""

import random
from itertools import permutations

from . import workload as w

BACKENDS = ("numpy", "eager", "compiled")
TARGET = {"arc": 857, "pool": 28935}
THREADS = {"arc": 4, "pool": 8}
HORIZON = 50
MEMORY = 2 * 1024**3
ATOL = 1e-10
SESSIONS = (0, 1)
REUSE = 1000
GAIN = 0.20
QUALITY_TOL = 0.005
CHECKS = (*range(w.STEP, w.BUDGET, w.STEP), w.BUDGET)
VALIDATION = {
    "arc": "cdaee5fb3bc6c3f0f6b480b29c63af276c9de53908340f3d8e66425bb6ec2a06",
    "pool": "060c9bd2987c2dc0b439d9c3bd52c02d38820acf2ca2757c2722170dd2b3d9ad",
}


REPEAT = "refresh-v2"


def schedule(size, session, *, repeat=False):
    """Cold triplet then a balanced shuffle of the six possible orders."""
    base = 10_000 + 1000 * list(w.SIZES).index(size) + 100 * session
    if repeat:
        base += 20_000
    rng = random.Random(base)
    warm = list(permutations(BACKENDS))
    rng.shuffle(warm)
    for block, order in enumerate([rng.sample(BACKENDS, 3), *warm]):
        for method in order:
            yield block, method, base + block * 3 + BACKENDS.index(method)


def pairs(size, session):
    """Reuse the two native CUDA seeds per block, reversing order per pair."""
    seeds = [
        seed
        for block, key, seed in schedule(size, session, repeat=True)
        if block and key != "numpy"
    ]
    for i, seed in enumerate(seeds):
        yield seed, BACKENDS[1:] if (i + session) % 2 == 0 else BACKENDS[:0:-1]
