"""Restore paired paths without exposing validation to the stop rule."""

import json
from dataclasses import dataclass
from pathlib import Path

from benchmarks.noisy import analysis as m9
from benchmarks.noisy.rules import shortlist, usable
from benchmarks.noisy.run import ROOT, digest
from benchmarks.noisy.workload import BASE

HERE = Path(__file__).parent
PLAN = json.loads((HERE / "protocol.json").read_text())
BUDGETS = PLAN["budgets"]


@dataclass(frozen=True)
class Prefix:
    ids: tuple
    winner: int | None
    ratio: float | None
    work: int
    coordinator: int
    errors: int
    violations: int

    @property
    def cost(self):
        return self.work + self.coordinator


def prefix(bill):
    rows = bill["rows"]
    top = shortlist(rows)
    winner = top[0] if top else None
    times = {r["config"]: r["latency"] for r in rows if usable(r)}
    return Prefix(
        tuple(r["config"] for r in rows),
        winner,
        times[winner] / times[BASE] if BASE in times and top else None,
        bill["work"],
        bill["coordinator"],
        sum(r["status"] != "ok" for r in rows),
        sum(r["status"] == "ok" and not usable(r) for r in rows),
    )


def load(series, root=ROOT):
    hashes = json.loads((HERE / "inputs.json").read_text())
    for name, expected in hashes.items():
        if "/" not in name or name.startswith(series + "/"):
            m9.require(digest(root / name) == expected, f"Changed input {name}")
    return m9.read_series(root / series, series)[1]


def restore(pairs):
    paths = {}
    for block, ((log, runs), _) in enumerate(pairs):
        for method, seed, rule, _, batches in m9.paths(log, runs):
            if rule != PLAN["rule"]:
                continue
            grid = method == "grid"
            limit = PLAN["grid"] if grid else BUDGETS[-1]
            m9.require(
                len(batches) * 2 == limit
                and all(len(b["attempts"]) == 2 for b in batches),
                "Incomplete pair",
            )
            cells = {
                k: prefix(log.bill(batches[: k // 2], k))
                for k in ([limit] if grid else BUDGETS)
            }
            cells["time"] = prefix(log.bill(batches, limit, PLAN["deadline_ns"]))
            paths[block, method, seed] = cells
    m9.require(len(paths) == 10 * len(pairs), "Missing paths")
    return paths


def controls(pairs):
    result = {}
    for block, (_, (log, _)) in enumerate(pairs):
        checked = m9.validation(log)
        m9.require(BASE in checked, "Incomplete comparison: invalid baseline")
        prices = {}
        for r in log.rows:
            if r["role"] == "check":
                prices.setdefault(r["config"], []).append(r["work"])
        result[block] = (checked, prices)
    return result


def outcome(p, control, n, calls=0):
    checked, prices = control
    failed = p.winner is not None and p.winner not in checked
    service = checked.get(p.winner, checked[BASE])
    charge = 0
    if calls and p.winner not in (None, BASE):
        work = prices[p.winner][:calls]
        m9.require(len(work) == calls, "Missing confirmation work")
        charge = sum(work)
    return dict(
        keep=n * checked[BASE],
        service=service,
        confirmation=charge,
        failed=failed,
        total=p.cost + charge + n * service,
    )


def reconcile(pairs, paths, checks):
    count = 0
    for row in m9.evaluate(pairs):
        if row["rule"] != PLAN["rule"]:
            continue
        b, m, s = row["block"], row["method"], row["seed"]
        k = "time" if row["mode"] == "time" else (36 if m == "grid" else 20)
        p = paths[b, m, s][k]
        values = outcome(p, checks[b], 1000)
        expected = dict(
            ids=" ".join(map(str, p.ids)),
            attempts=len(p.ids),
            winner=p.winner,
            work=p.work,
            coordinator=p.coordinator,
            cost=p.cost,
            errors=p.errors,
            violations=p.violations,
            service=values["service"],
            baseline=values["keep"] // 1000,
            saving=values["keep"] - values["total"],
            fallback=p.winner is None or values["failed"],
        )
        m9.require(
            all(row[key] == v for key, v in expected.items()),
            f"M9 mismatch {b, m, s, k}",
        )
        count += 1
    m9.require(count == 20 * len(pairs), "Missing M9 controls")
    return count


if __name__ == "__main__":
    for series in PLAN["blocks"]:
        pairs = load(series)
        print(series, reconcile(pairs, restore(pairs), controls(pairs)))
