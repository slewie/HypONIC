"""Shared state for optimizers that update individual population members."""

import numpy as np

from hyponic.optimizers.base_optimizer import BaseOptimizer


class PopulationOptimizer(BaseOptimizer):
    """Record every evaluated improvement, including candidates later discarded."""

    tracks_current_best = True

    def __init__(self, *, minmax, **kwargs):
        super().__init__(**kwargs)
        self._direction = self.minmax = minmax
        self.best_score = self.best_solution = self.fitness = None

    def reset_run(self):
        super().reset_run()
        self.best_score = self.best_solution = self.fitness = None

    def initialize(self, problem_dict):
        self.reset_run()
        self.minmax = self._direction
        super().initialize(problem_dict)
        # Keep scalar types across in-place updates, including large integer scores.
        self.fitness = np.array([self._evaluate(x) for x in self.coords], dtype=object)
        if self.best_score is None:
            raise ValueError("No finite objective value in the initial population")
        self.history.record_initial_best()

    def _better(self, score, incumbent):
        return score < incumbent if self.minmax == "min" else score > incumbent

    def _evaluate(self, point):
        score = self.function(point.copy())
        if isinstance(score, (int, np.integer)):
            score = int(score)
        else:
            score = float(score)
            if not np.isfinite(score):
                return np.inf if self.minmax == "min" else -np.inf
        if self.best_score is None or self._better(score, self.best_score):
            self.best_score = score
            self.best_solution = point.copy()
        return score

    def _preference_weights(self):
        """Positive rank weights work for either direction, ties and signed scores."""
        values, ranks = np.unique(self.fitness, return_inverse=True)
        return len(values) - ranks if self.minmax == "min" else ranks + 1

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
