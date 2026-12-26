"""Numerical and proposal invariants shared by GPU benchmark reports."""

from functools import lru_cache
from math import isfinite
from random import Random
from statistics import median

from .protocol import MEMORY_LIMIT, REPLAYS, SAMPLES, SHARED_BYTES, grid


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (float, int) and isfinite(value)


def verify(row, *, cold=False, elapsed=None):
    """Elapsed and first launch are ms. Host and device samples are µs per call."""
    error = row["error"]
    if error is not None:
        require(
            isinstance(error, str)
            and bool(error)
            and row["us"] is None
            and "device_us" not in row
            and "host_us" not in row,
            "Ranked a failed measurement",
        )
    builds, hits = row["builds"], row["disk_hits"]
    require(
        type(builds) is int
        and type(hits) is int
        and hits == 0
        and (builds == int(cold) or (cold and error is not None and builds == 0)),
        "Invalid build count or cache hit",
    )
    require(
        type(row["peak_bytes"]) is int and 0 < row["peak_bytes"] <= MEMORY_LIMIT,
        "Memory outside budget",
    )
    first = row.get("first_ms")
    require(
        (error is not None and "first_ms" not in row) or (number(first) and first > 0),
        "Invalid first launch",
    )
    minimum = first or 0
    if error is None:
        for name in ("host_us", "device_us"):
            samples = row[name]
            require(
                len(samples) == SAMPLES and all(number(x) and x > 0 for x in samples),
                "Invalid samples",
            )
        require(
            number(row["us"]) and row["us"] == median(row["device_us"]), "Invalid score"
        )
        minimum += max(sum(row["host_us"]), sum(row["device_us"])) * REPLAYS / 1000
    if "reference" in row:
        ref = row["reference"]
        minimum += (
            ref.get("first_ms", 0)
            + max(sum(ref.get("host_us", ())), sum(ref.get("device_us", ())))
            * REPLAYS
            / 1000
        )
    if elapsed is not None:
        # Rounded cumulative endpoints, first launch and seven averaged samples.
        require(
            number(elapsed) and elapsed > 0 and elapsed + 0.0003 >= minimum,
            "Impossible trial duration",
        )


@lru_cache(maxsize=256)
def check_path(scale, method, seed, path):
    """Reconstruct issued tiles in order. Never use independent verification scores."""
    tiles = grid(scale)
    if method == "autotune":
        order = [i for i, t in enumerate(tiles) if t.shared_bytes <= SHARED_BYTES]
        Random(seed).shuffle(order)
        require(
            [(i, o) for i, o, _ in path] == [(i, "grid") for i in order],
            "Wrong exhaustive order",
        )
        return
    from .tune import search

    cursor = 0

    def answer(tile, origin):
        nonlocal cursor
        require(cursor < len(path), "Short proposal trace")
        index, source, value = path[cursor]
        require(tile == tiles[index] and source == origin, "Wrong proposal or origin")
        cursor += 1
        return value

    search(method, scale, seed, answer)
    require(cursor == len(path), "Unexpected extra proposals")


def check_monitor(rows, *, required=False):
    """Previous archives have no adjacent reference. Never invent one."""
    if not required and all(
        "position" not in row and "reference" not in row for row in rows
    ):
        return
    for i, row in enumerate(rows, 1):
        require(
            type(row.get("position")) is int and row["position"] == i,
            "Unexpected execution order",
        )
        due = i % 4 == 0 or i == len(rows)
        require(("reference" in row) == due, "Missing or misplaced reference")
        if due:
            verify(row["reference"])


def check_device(state):
    require(
        type(state.get("utc_ns")) is int and state["utc_ns"] > 0,
        "Invalid device timestamp",
    )
    if "unavailable" in state:
        require(bool(state["unavailable"]), "Missing telemetry reason")
        return
    require(
        all(type(state.get(k)) is int for k in ("temperature_c", "sm_mhz", "busy_pct"))
        and state["sm_mhz"] >= 0
        and 0 <= state["busy_pct"] <= 100,
        "Invalid device state",
    )
