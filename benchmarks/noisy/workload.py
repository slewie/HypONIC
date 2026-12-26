"""Exact blocked maximum inner product search. All durations use nanoseconds."""

import hashlib
from itertools import product
from time import perf_counter_ns

import numpy as np

ROWS = (16, 24, 32, 48, 64, 96)
COLS = (512, 768, 1024, 1536, 2048, 3072)
GRID = tuple(product(ROWS, COLS))
BASE = GRID.index((32, 1024))
CAP = 512 * 1024
TIMEOUT = 50_000_000


def retrieve(queries, docs, tile):
    height, width = tile
    result = np.empty(len(queries), dtype=np.intp)
    peak = 0
    for i in range(0, len(queries), height):
        batch = queries[i : i + height]
        best = np.full(len(batch), -np.inf, dtype=np.float32)
        ids = result[i : i + height]
        rows = np.arange(len(batch))
        for j in range(0, len(docs), width):
            scores = batch @ docs[j : j + width].T
            peak = max(peak, scores.nbytes)
            winners = scores.argmax(axis=1)
            values = scores[rows, winners]
            update = values > best
            best[update] = values[update]
            ids[update] = j + winners[update]
            del scores
    return result, peak


class Workload:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.queries, self.docs = (
            rng.integers(-8, 9, (n, 64)).astype(np.float32) for n in (96, 6144)
        )
        self.digest = hashlib.sha256(
            self.queries.tobytes() + self.docs.tobytes()
        ).hexdigest()
        self.reference = (self.queries @ self.docs.T).argmax(axis=1)
        retrieve(self.queries, self.docs, GRID[BASE])

    def measure(self, config):
        tile = GRID[config]
        start = perf_counter_ns()
        try:
            actual, peak = retrieve(self.queries, self.docs, tile)
            latency = perf_counter_ns() - start
            status = "ok" if np.array_equal(actual, self.reference) else "error"
        except (ArithmeticError, ValueError, MemoryError, RuntimeError):
            latency, peak, status = None, None, "error"
        work = perf_counter_ns() - start
        if status == "ok" and work > TIMEOUT:
            status = "timeout"
        return dict(status=status, latency=latency, peak=peak, work=work)
