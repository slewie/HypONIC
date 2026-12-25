"""Fixed hypotheses and constrained selection for the two-model replay."""

from dataclasses import dataclass

import numpy as np

MODELS = ("gpt-3.5-turbo-1106", "gpt-4-1106-preview")
TASKS = ("arc-challenge", "hellaswag", "mmlu")
BUDGETS = (20, 60, 200)
SEEDS = range(10)
METHODS = (("random", 1), ("tpe", 1), ("tpe", 10), ("iwpso", 10))
TARGETS = ("quality", "price")
UNITS = 10**9  # integer nanodollars


@dataclass(frozen=True)
class Score:
    hits: int
    cost: int


@dataclass(frozen=True)
class Limits:
    floor: int
    cap: int
    max_cost: int

    def feasible(self, score, target):
        if target == "quality":
            return score.hits >= self.floor
        if target == "price":
            return score.cost <= self.cap
        raise ValueError(target)

    def loss(self, score):
        # Even the largest possible bill costs less than one missed hit below the floor.
        return max(0, self.floor - score.hits) + score.cost / (self.max_cost + 1)

    def rank(self, score, target):
        ok = self.feasible(score, target)
        if (target == "quality") == ok:
            return (not ok, score.cost, -score.hits)
        return (not ok, -score.hits, score.cost)


@dataclass(frozen=True)
class Outcomes:
    """Columns follow MODELS. Prices are already rounded per response."""

    correct: np.ndarray
    costs: np.ndarray

    def __post_init__(self):
        if (
            self.correct.ndim != 2
            or self.correct.shape[1] != 2
            or len(self.correct) == 0
            or self.correct.shape != self.costs.shape
        ):
            raise ValueError("Expected a nonempty pair of n by 2 tables")
        if not np.isin(self.correct, [0, 1]).all():
            raise ValueError("Expected binary correctness")
        if (
            self.costs.dtype.kind not in "iu"
            or self.costs.min() < 0
            or int(self.costs.max()) * len(self.costs) > np.iinfo(np.int64).max
        ):
            raise ValueError("Expected nonnegative integer costs with a safe total")

    def selected(self, choices):
        if choices.shape != (len(self.correct),) or choices.dtype != np.bool_:
            raise ValueError("Expected one boolean choice per question")
        rows = np.arange(len(choices))
        cols = choices.astype(int)
        return self.correct[rows, cols], self.costs[rows, cols]

    def score(self, choices):
        hits, costs = self.selected(choices)
        return Score(int(hits.sum()), int(costs.sum()))

    def limits(self):
        return Limits(
            int(self.correct[:, 1].sum()) - len(self.correct) // 100,
            int(self.costs[:, 1].sum()) * 3 // 4,
            int(self.costs.max(axis=1).sum()),
        )
