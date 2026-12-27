"""Shared state for optimizers that update individual population members."""

from math import isfinite
from numbers import Real

import numpy as np

from hyponic.optimizers.base_optimizer import _EvaluatedOptimizer


def nonnegative(value, name):
    """Validate a finite scalar before starting an expensive objective."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        x = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not isfinite(x) or x < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return x


class PopulationOptimizer(_EvaluatedOptimizer):
    """Record every evaluated improvement, including candidates later discarded."""

    def __init__(self, *, minmax, seed=None, max_evals=None, **kwargs):
        super().__init__(minmax=minmax, seed=seed, max_evals=max_evals, **kwargs)
        self.best_score = self.best_solution = self.fitness = None

    def _reset_results(self):
        self.best_score = self.best_solution = self.fitness = None

    def _epochs(self):
        for epoch in range(self._run_epochs):
            if not self._batch_size():
                break
            yield epoch

    def initialize(self, problem_dict):
        population = self._start(problem_dict)
        try:
            scores = [self._evaluate(point) for point in population]
            if self.best_score is None:
                raise ValueError("No finite objective value in the initial population")
        except Exception:
            self._reset_results()
            raise
        self.fitness = np.array(scores, dtype=object)
        self.history.record_initial_best()

    def _evaluate(self, point):
        score = super()._evaluate(point)
        if score not in (np.inf, -np.inf) and (
            self.best_score is None or self._is_better(score, self.best_score)
        ):
            self.best_score = score
            self.best_solution = point.copy()
        return score

    def _ranked(self, scores, *, worst_first=False):
        """Stable ordering, including ties and integers too large for float64."""
        descending = (self.minmax == "max") != worst_first
        return sorted(range(len(scores)), key=scores.__getitem__, reverse=descending)

    def _preference_weights(self):
        """Rank finite scores by preference. Fall back to uniform if all failed."""
        valid = np.abs(self.fitness) != np.inf
        if not np.any(valid):
            return np.ones(len(self.fitness))
        values, ranks = np.unique(self.fitness[valid], return_inverse=True)
        weights = np.zeros(len(self.fitness))
        weights[valid] = len(values) - ranks if self.minmax == "min" else ranks + 1
        return weights

    def get_best_score(self):
        return self.best_score

    def get_best_solution(self):
        return None if self.best_solution is None else self.best_solution.copy()

    def get_current_best_score(self):
        if self.fitness is None:
            return None
        score = self._minmax()(self.fitness)
        return score if isinstance(score, int) or np.isfinite(score) else None

    def get_current_best_solution(self):
        if self.get_current_best_score() is None:
            return None
        return self.coords[self._argminmax()(self.fitness)].copy()
