"""Workloads and decision rules fixed before timing. Importable on a CPU."""

from dataclasses import dataclass
from itertools import product

SEEDS = tuple(range(5))
SOURCES = {"small": (256, 256, 256), "large": (1023, 1001, 513)}
HOLDOUT = {"small": (257, 193, 259), "large": (1024, 1024, 512)}
BUDGET = {"small": 8, "large": 16}
METHODS = ("random", "iwpso", "tpe", "autotune")
SLOWDOWN = 1.05
WARMUP, SAMPLES, REPLAYS = 5, 7, 32
SHARED_BYTES = 96 * 1024
MEMORY_LIMIT = 2 * 1024**3

SIZES = ((32, 16), (256, 64), (1024, 128), (4096, 256))
TARGETS = {"sphere": 0.1, "ensemble": 0.05}
GENERATIONS = 20


@dataclass(frozen=True)
class Tile:
    BM: int
    BN: int
    BK: int
    num_warps: int
    num_stages: int

    @property
    def shared_bytes(self):
        return 2 * (self.BM + self.BN) * self.BK * self.num_stages


def space(scale):
    if scale == "small":
        return dict(
            BM=[32, 64], BN=[32, 64], BK=[32], num_warps=[2, 4], num_stages=[2, 3]
        )
    if scale == "large":
        return dict(
            BM=[32, 64, 128],
            BN=[32, 64, 128],
            BK=[32, 64],
            num_warps=[4, 8],
            num_stages=[2, 4],
        )
    raise ValueError(scale)


def grid(scale):
    return [Tile(*v) for v in product(*space(scale).values())]
