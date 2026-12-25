"""Pick three sources from a complete, synthetic question-by-source log.

Each row represents one question. Columns are stable source IDs 0 through 6.
A 1 means a hit, a 0 means a completed query with no hit. None marks a
missing query. Coverage is unknown for incomplete logs, so reject them.
The split is by question. Each selected policy costs three queries per new
question. Replaying a subset uses stored hits and makes no live requests.
"""

from dataclasses import dataclass
from itertools import combinations
from random import Random

import hyponic as hp

SOURCES = range(7)
SUBSETS = list(combinations(SOURCES, 3))


def sample_log():
    rng = Random(42)
    rows = [
        tuple(int(rng.random() < p) for p in (0.25, 0.3, 0.2, 0.4, 0.35, 0.2, 0.3))
        for _ in range(100)
    ]
    return rows[:80], rows[80:]


def read_log(rows):
    """Snapshot each row once so validation cannot exhaust a one-shot iterator."""
    message = "Expected complete rows of seven binary hits"
    try:
        log = tuple(tuple(row) for row in rows)
    except TypeError as exc:
        raise ValueError(message) from exc
    if not log or any(
        len(row) != len(SOURCES) or any(x not in (0, 1) for x in row) for row in log
    ):
        raise ValueError(message)
    return log


def covered(rows, subset):
    return sum(any(row[i] for i in subset) for row in rows)


@dataclass(frozen=True)
class Result:
    subset: tuple
    proposals: int
    unique: int
    train_hits: int
    test_hits: int


def replay(train, test, method):
    train = read_log(train)
    test = read_log(test)
    cache = {}
    proposals = 0

    def score(subset):
        nonlocal proposals
        proposals += 1
        key = tuple(sorted(subset))
        if key not in cache:
            cache[key] = covered(train, key)
        return cache[key]

    if method == "greedy":
        chosen = ()
        for _ in range(3):
            chosen = max((chosen + (i,) for i in SOURCES if i not in chosen), key=score)
        chosen = tuple(sorted(chosen))
    elif method == "random":
        result = hp.minimize(
            lambda cfg: -score(cfg["sources"]),
            {"sources": SUBSETS},
            method="random",
            seed=42,
            max_evals=18,
        )
        chosen = result.best_params["sources"]
    elif method == "exhaustive":
        chosen = max(SUBSETS, key=score)
    else:
        raise ValueError(method)
    return Result(chosen, proposals, len(cache), cache[chosen], covered(test, chosen))


if __name__ == "__main__":
    training, held_out = sample_log()
    print(f"Questions: {len(training)} training, {len(held_out)} held out")
    for strategy in ("greedy", "random", "exhaustive"):
        print(strategy, replay(training, held_out, strategy))
