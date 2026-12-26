"""Batch policies over whole categories for the Study coordinator."""

from random import Random as Generator

import numpy as np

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
