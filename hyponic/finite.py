"""Sparse bookkeeping for named, finite search spaces."""

from math import prod
from random import Random

from .journal import encode
from .space import Discrete


class Domain:
    """A point uses the first original index of each decoded category."""

    def __init__(self, space, seed):
        self.names = tuple(space.dimensions)
        self.indices = []
        self.aliases = []
        for axis in space.dimensions.values():
            if not isinstance(axis, Discrete):
                raise ValueError("Finite search requires discrete axes")
            index = {}
            self.aliases.append(
                tuple(index.setdefault(encode(v), i) for i, v in enumerate(axis.values))
            )
            self.indices.append(index)
        self.axes = tuple(tuple(d.values()) for d in self.indices)
        self.size = prod(map(len, self.axes))
        self.seen = set()
        self.forbidden = set()
        self.rng = Random(None if seed is None else int(seed) + 9817)

    def point(self, params):
        if params.keys() != set(self.names):
            raise ValueError("Expected one value for each parameter")
        try:
            return tuple(
                index[encode(params[name])]
                for index, name in zip(self.indices, self.names)
            )
        except KeyError as exc:
            raise ValueError("Unknown category in finite point") from exc

    def decode(self, coords):
        return tuple(
            axis[min(len(axis) - 1, max(0, int(x)))]
            for x, axis in zip(coords, self.aliases)
        )

    def draw(self, blocked):
        """Draw uniformly among unused points without expanding the product."""
        if len(blocked) >= self.size:
            raise ValueError("No unused points")
        for _ in range(8):
            point = tuple(self.rng.choice(axis) for axis in self.axes)
            if point not in blocked:
                return point
        # Select a uniform unused rank, skipping the occupied ranks.
        rank = self.rng.randrange(self.size - len(blocked))
        for taken in sorted(self.rank(p) for p in blocked):
            if taken > rank:
                break
            rank += 1
        point = []
        for axis in reversed(self.axes):
            rank, i = divmod(rank, len(axis))
            point.append(axis[i])
        return tuple(reversed(point))

    def rank(self, point):
        number = 0
        for axis, value in zip(self.axes, point):
            number = number * len(axis) + axis.index(value)
        return number

    def prepare(self, points, initial, unique):
        """Repair the actual solver population, including pending siblings."""
        blocked = self.seen | self.forbidden
        origins = []
        for i, row in enumerate(points):
            if unique and len(blocked) == self.size:
                break
            source = "optimizer"
            if i < len(initial):
                row[:] = self.point(initial[i])
                source = "initial"
            p = self.decode(row)
            if p in self.forbidden or (unique and p in blocked):
                source = "forbidden" if p in self.forbidden else "duplicate"
                p = self.draw(blocked if unique else self.forbidden)
                row[:] = p
            origins.append(source)
            blocked.add(p)
        return points[: len(origins)], origins
