"""Random search over continuous, mixed and finite spaces."""

from math import prod
from random import Random as IndexRandom

import numpy as np

from hyponic.optimizers.base_optimizer import GenerationalOptimizer
from hyponic.space import Discrete


def _unique_indices(values):
    """Keep distinct types such as True and 1 while collapsing repeated choices."""
    seen = set()
    indices = []
    for i, value in enumerate(values):
        key = (type(value), value)
        try:
            if key in seen:
                continue
            seen.add(key)
        except TypeError:
            if any(
                type(value) is type(values[j]) and np.array_equal(value, values[j])
                for j in indices
            ):
                continue
        indices.append(i)
    return indices


def _finite_axes(space):
    """Return possible encoded coordinates, or None for a continuous search."""
    axes = []
    for dim in space.dimensions.values():
        if isinstance(dim, Discrete):
            axes.append(_unique_indices(dim.values))
        elif dim.bounds[0] == dim.bounds[1]:
            axes.append([dim.bounds[0]])
        else:
            return None
    return axes


class Random(GenerationalOptimizer):
    """Uniform random search. Finite named spaces default to sampling without replacement."""

    def __init__(
        self,
        epoch=10,
        population_size=None,
        minmax=None,
        verbose=False,
        mode="single",
        n_workers=4,
        early_stopping=None,
        *,
        seed=None,
        max_evals=None,
        replace=False,
        **kwargs,
    ):
        super().__init__(
            population_size=population_size,
            minmax=minmax,
            seed=seed,
            max_evals=max_evals,
            **kwargs,
        )
        self.epoch = epoch
        self.verbose = verbose
        self.mode = mode
        self.n_workers = n_workers
        self.early_stopping = early_stopping
        self.replace = replace
        self.best_score = self.best_solution = None

    def _evaluation_limit(self, problem_dict):
        limit = super()._evaluation_limit(problem_dict)
        space = problem_dict.get("space")
        self._axes = None if self.replace or space is None else _finite_axes(space)
        if self._axes is None:
            return limit
        self._remaining = prod(map(len, self._axes))
        self._swaps = {}
        # randrange supports Cartesian products larger than a machine integer.
        self._indices = IndexRandom(self.rng.bytes(16))
        return self._remaining if limit is None else min(limit, self._remaining)

    def _draw_point(self):
        # Sparse Fisher-Yates shuffle. Only visited indices need storage.
        slot = self._indices.randrange(self._remaining)
        self._remaining -= 1
        index = self._swaps.get(slot, slot)
        last = self._swaps.pop(self._remaining, self._remaining)
        if slot != self._remaining:
            self._swaps[slot] = last
        point = []
        for axis in self._axes:
            index, digit = divmod(index, len(axis))
            point.append(axis[digit])
        return point

    def _create_population(self):
        if self._axes is None:
            return super()._create_population()
        return np.array(
            [self._draw_point() for _ in range(self._batch_size())], dtype=float
        )

    def _reset_results(self):
        self.best_score = self.best_solution = None
        self._axes = self._swaps = None

    def initialize(self, problem_dict):
        super().initialize(problem_dict)
        self._evaluate_batch()
        self.history.record_initial_best()

    def evolve(self, current_epoch):
        self.coords = self._create_population()
        self._evaluate_batch()

    def _evaluate_batch(self):
        self._evaluate_population(self.coords)
        current = self.get_current_best_score()
        if current is not None and (
            self.best_score is None or self._is_better(current, self.best_score)
        ):
            self.best_score = current
            self.best_solution = self.get_current_best_solution()

    def get_best_score(self):
        return self.best_score

    def get_best_solution(self):
        return None if self.best_solution is None else self.best_solution.copy()
