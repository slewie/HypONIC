"""Reconstruct the archived search before the Flash Attention log correction."""

import json

from . import scenario as s
from . import search
from .observations import require, stats

# These two existing archives share all inputs and the first 18 measurements.
# Pin the correction independently of either file (including both digests).
SERIES = "a075e4bc727043428a2cf1433d857f8d"
RECORD = "c330cfc1631e78cdd5d0893b85d80e64b6c5877f62a7d7cf44c608276baea737"


def verify(directory, locked, audit=False):
    path = directory / "correction.json"
    backup = directory / "first_pass.json"
    if locked["session"] != SERIES:
        require(not path.exists() and not backup.exists(), "Unrelated correction log")
        return None
    require(path.is_file(), "Missing correction log for archived series")
    record = json.loads(path.read_text(encoding="utf-8"))
    require(record["corrected_digest"] == s.digest(locked), "Unrelated correction log")
    require(s.digest(record) == RECORD, "Changed correction record")
    require(backup.is_file(), "Missing first pass")
    first = json.loads(backup.read_text(encoding="utf-8"))
    n = record["reused_processes"]
    require(n == len(s.METHODS) * (s.BUDGET - s.WIDTH), "Invalid recovery boundary")
    prefix = [
        dict(r, status="settings") if i in record["verified"] else r
        for i, r in enumerate(locked["runs"][:n])
    ]
    rows = prefix + first["suffix"]
    original = dict(
        locked,
        runs=rows,
        setup=first["setup"],
        elapsed=record["first_pass_ms"],
        batches=first["batches"],
        choices=first["choices"],
    )
    require(s.digest(original) == record["first_digest"], "First pass mismatch")
    for r in rows:
        stats(r)
    require(
        search.same_choices(first["choices"], search.selections(original, audit)),
        "First selection changed",
    )
    discarded = [
        dict(
            point=r["key"]["point"],
            label=r["key"]["label"],
            wall=r["wall"],
            journal=r["journal"],
        )
        for r in first["suffix"]
    ]
    require(discarded == record["discarded"], "Changed superseded charges")
    for j in range(n // s.WIDTH):
        require(
            first["batches"][j]["proposal"] == locked["batches"][j]["proposal"],
            "Reused a different proposal",
        )
    if audit:
        for source in ("random", "local"):
            require(
                search.anchor_check(locked, source) == (3, [15, 8]),
                "Anchor replay changed",
            )
    return record
