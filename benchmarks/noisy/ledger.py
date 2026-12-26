"""Physical observations and the separate, counterfactual per-decision bill."""

import json
from pathlib import Path

from .workload import GRID, TIMEOUT

PLAN = json.loads(Path(__file__).with_name("protocol.json").read_text())
SEARCH = ("first", "repeat")
ROLES = {"search": (*SEARCH, "control"), "validation": ("check", "control")}


def duration(value):
    if type(value) is not int or value < 0:
        raise ValueError("Invalid nanosecond duration")
    return value


def check_result(result, config):
    status = result["status"]
    latency = result["latency"]
    work = duration(result["work"])
    if status not in ("ok", "timeout", "error"):
        raise ValueError("Unresolved or invalid outcome")
    if status == "error" and latency is None and result["peak"] is None:
        return
    h, w = GRID[config]
    if not 0 < duration(latency) <= work or result["peak"] != 4 * h * w:
        raise ValueError("Inconsistent duration or tile")
    if status != "error" and (work > TIMEOUT) != (status == "timeout"):
        raise ValueError("Timeout mismatch")


class Ledger:
    """An attempt ID is scoped to one (session, block, phase) envelope."""

    def __init__(self, session, block, phase, limit):
        if not session or phase not in ROLES or block < 0 or limit <= 0:
            raise ValueError("Invalid envelope")
        self.key = dict(session=session, block=block, phase=phase, limit=limit)
        self.rows = []

    @property
    def remaining(self):
        return self.key["limit"] - len(self.rows)

    def reserve(self, config, role):
        if not self.remaining or role not in ROLES[self.key["phase"]]:
            raise ValueError("Budget exhausted or invalid role")
        if type(config) is not int or not 0 <= config < len(GRID):
            raise ValueError("Invalid config")
        if role in SEARCH:
            prior = [
                r for r in self.rows if r["config"] == config and r["role"] in SEARCH
            ]
            if len(prior) != int(role == "repeat") or any(
                r["status"] == "unknown" for r in prior
            ):
                raise ValueError("Duplicate or missing original")
        attempt = len(self.rows)
        self.rows.append(
            dict(attempt=attempt, config=config, role=role, status="unknown")
        )
        return attempt

    def settle(self, attempt, result):
        if type(attempt) is not int or not 0 <= attempt < len(self.rows):
            raise ValueError("Unknown attempt")
        row = self.rows[attempt]
        if set(result) != {"status", "work", "latency", "peak"}:
            raise ValueError("Unexpected result fields")
        check_result(result, row["config"])
        if row["status"] != "unknown" and row != {**row, **result}:
            raise ValueError("Conflicting reply")
        row.update(result)

    def snapshot(self):
        return dict(**self.key, rows=[r.copy() for r in self.rows])

    @classmethod
    def restore(cls, snapshot, **expected):
        obj = cls(**expected)
        if {k: v for k, v in snapshot.items() if k != "rows"} != obj.key:
            raise ValueError("Different session, block, phase or limit")
        for raw in snapshot["rows"]:
            result = raw.copy()
            attempt = obj.reserve(result.pop("config"), result.pop("role"))
            if result.pop("attempt") != attempt:
                raise ValueError("Out-of-order attempt")
            if result != {"status": "unknown"}:
                obj.settle(attempt, result)
        return obj

    def bill(self, batches, budget, deadline=None):
        """Price the largest affordable serial prefix, validating the entire path."""
        used, seen, paid = set(), set(), []
        elapsed = work = repeat = overhead = 0
        for batch in batches:
            refs = batch["attempts"]
            if not refs or len(refs) > PLAN["width"]:
                raise ValueError("Invalid batch")
            group = []
            for ref in refs:
                if type(ref) is not int or not 0 <= ref < len(self.rows) or ref in used:
                    raise ValueError("Cache hit or invalid attempt")
                row = self.rows[ref]
                if row["role"] not in SEARCH or row["status"] == "unknown":
                    raise ValueError("Control or unresolved observation")
                if (row["config"] in seen) != (row["role"] == "repeat"):
                    raise ValueError("Incorrect occurrence")
                used.add(ref)
                seen.add(row["config"])
                group.append(row)
            if len(used) > budget:
                raise ValueError("Decision exceeds budget")
            cost = sum(x["work"] for x in group)
            cpu = duration(batch["coordinator"])
            elapsed += cost + cpu
            if deadline is None or elapsed <= deadline:
                work += cost
                overhead += cpu
                repeat += sum(x["work"] for x in group if x["role"] == "repeat")
                paid.extend(dict(x, completed=elapsed) for x in group)
        return dict(
            rows=paid,
            work=work,
            coordinator=overhead,
            repeat=repeat,
            cost=work + overhead,
        )
