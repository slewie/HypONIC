"""Batch policies over whole categories for the Study coordinator."""

from random import Random as Generator

import numpy as np

from .genetic_based.GA import GA
from .random_search import Random


def neighbors(point, axes):
    for i, axis in enumerate(axes):
        for value in axis:
            if value != point[i]:
                yield (*point[:i], value, *point[i + 1 :])


class Local(Random):
    """Expand one-coordinate changes around the best observed points."""

    def __init__(self, *, startup="random", **kwargs):
        if startup not in ("random", "balanced"):
            raise ValueError("Expected random or balanced startup")
        self.startup = startup
        super().__init__(replace=True, **kwargs)

    def _start(self, problem_dict):
        self.domain = problem_dict["domain"]
        self.generator = Generator(None if self.seed is None else 4100 + int(self.seed))
        self.archive = {}
        self.origins = []
        points = super()._start(problem_dict)
        if self.startup == "balanced":
            for j, axis in enumerate(self.domain.axes):
                for i in range(0, len(points), len(axis)):
                    rows = points[i : i + len(axis)]
                    rows[:, j] = self.generator.sample(axis, len(rows))
        self.origins = [(self.startup, ())] * len(points)
        return points

    def observe(self, batch):
        for trial in batch:
            if trial.value is None:
                continue
            point = self.domain.point(trial.params)
            record = (trial.rank, trial.id)
            if point not in self.archive or record < self.archive[point]:
                self.archive[point] = record

    def _local(self, ranked, blocked, size):
        result = []
        for p in ranked:
            choices = sorted(
                q for q in neighbors(p, self.domain.axes) if q not in blocked
            )
            count = min(size - len(result), len(choices))
            for q in self.generator.sample(choices, count):
                result.append((q, "neighbor", (self.archive[p][1],)))
                blocked.add(q)
            if len(result) == size:
                break
        return result

    def _select(self, ranked, blocked, size):
        return self._local(ranked, blocked, size)

    def _propose(self):
        size = self._batch_size()
        blocked = self.domain.seen | self.domain.forbidden
        ranked = sorted(self.archive, key=self.archive.get)
        group = self._select(ranked, blocked, size)
        while len(group) < size:
            if len(blocked) == self.domain.size:
                if self.unique:
                    break
                blocked = self.domain.forbidden.copy()
            p = self.domain.draw(blocked)
            blocked.add(p)
            group.append((p, "fallback", ()))
        self.origins = [(source, parents) for _, source, parents in group]
        self.coords = np.array([p for p, _, _ in group], dtype=float)
        return self.coords


def offspring(first, second, axes, rng, *, crossover, mutation):
    child = (
        [rng.choice(pair) for pair in zip(first, second)] if crossover else list(first)
    )
    mutable = [i for i, a in enumerate(axes) if len(a) > 1]
    if mutable and rng.random() < mutation:
        j = rng.choice(mutable)
        child[j] = rng.choice([x for x in axes[j] if x != child[j]])
    return tuple(child)


class DiscreteGA(Local):
    """Rank selection from an elite archive, followed by categorical variation."""

    def __init__(self, *, crossover=True, mutation=1.0, **kwargs):
        if type(crossover) is not bool or not 0 <= mutation <= 1:
            raise ValueError(
                "Expected boolean crossover and mutation probability in [0,1]"
            )
        self.crossover, self.mutation = crossover, mutation
        super().__init__(**kwargs)

    def _start(self, problem_dict):
        self.rejected_children = 0
        return super()._start(problem_dict)

    def _genetic(self, ranked, blocked, size):
        pool = ranked[: self.population_size]
        if not pool or size <= 0:
            return []
        group = []
        weights = range(len(pool), 0, -1)
        for _ in range(8 * size):
            a, b = self.generator.choices(pool, weights, k=2)
            point = offspring(
                a,
                b,
                self.domain.axes,
                self.generator,
                crossover=self.crossover,
                mutation=self.mutation,
            )
            if point in self.domain.forbidden or self.unique and point in blocked:
                self.rejected_children += 1
                continue
            parents = (a, b) if self.crossover else (a,)
            group.append(
                (point, "offspring", tuple(self.archive[p][1] for p in parents))
            )
            blocked.add(point)
            if len(group) == size:
                break
        return group

    def _select(self, ranked, blocked, size):
        return self._genetic(ranked, blocked, size)


class RankGA(GA):
    """Selection-only control with the original real-valued GA operators."""

    def _selection_probabilities(self):
        valid = [
            i for i, v in enumerate(self.scores) if isinstance(v, int) or np.isfinite(v)
        ]
        ranked = sorted(valid, key=self.scores.__getitem__)
        weights = np.zeros(len(self.scores))
        weights[ranked] = np.arange(len(valid), 0, -1)
        return weights / weights.sum()


class Memetic(DiscreteGA):
    """Allocate local slots first and pass unused capacity to the other policy."""

    def __init__(self, *, local_slots=2, **kwargs):
        super().__init__(**kwargs)
        if type(local_slots) is not int or not 0 <= local_slots <= self.population_size:
            raise ValueError("local_slots must fit the population")
        self.local_slots = local_slots

    def _select(self, ranked, blocked, size):
        if self.local_slots == 0:
            return self._genetic(ranked, blocked, size)
        if self.local_slots == self.population_size:
            return self._local(ranked, blocked, size)
        local = self._local(ranked, blocked, min(self.local_slots, size))
        children = self._genetic(ranked, blocked, size - len(local))
        group = local + children
        if len(group) < size:
            group.extend(self._local(ranked, blocked, size - len(group)))
        return group
