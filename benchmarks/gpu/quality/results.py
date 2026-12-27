"""Check the frozen search log before accessing any holdout outcomes."""

import argparse
import json
from itertools import product
from math import isfinite

import numpy as np

from . import protocol as p
from . import workload as w
from .evidence import DATA, digest, finite, gate, read, require, validate_pairs

# Fingerprints of the independent scoring inputs. Never imported by the timer.
TEST_INPUTS = {
    "arc": "dbdf24cdd7620bebbfa208e7654310be4a87836a410234fe8d6867201a09db27",
    "pool": "3b0d17f3d3bbd6b39124ad0487c718560f14d2701efba527f027e4b4d5402c23",
}


def first(row, size):
    return next((t for t in row["trace"] if t[1] <= p.TARGET[size]), None)


def valid_point(point):
    return (
        isinstance(point, list)
        and len(point) == w.DIM
        and all(type(x) in (float, int) and isfinite(x) and -1 <= x <= 1 for x in point)
    )


def validate_row(row, size):
    trace = row["trace"]
    require(tuple(t[0] for t in trace) == p.CHECKS, "Missing checkpoint")
    prev, stamp = 23 * w.SIZES[size], 0
    for _, value, t in trace:
        require(
            type(value) is int and 0 <= value <= prev and finite(t) and t > stamp,
            "Invalid checkpoint",
        )
        prev, stamp = value, t
    require(
        row["ms"] == stamp and row["loss"] == prev and valid_point(row["position"]),
        "Invalid final result",
    )
    require(type(row["peak"]) is int and 0 < row["peak"] <= p.MEMORY, "Invalid peak")
    uses = row["compiler_ms"]
    require(
        bool(uses) == (row["block"] == 0 and row["method"] == "compiled")
        and all(finite(v) and v > 0 for v in uses)
        and sum(uses) <= stamp,
        "Invalid compilation",
    )
    hit = first(row, size)
    if hit:
        require(valid_point(row["first"]), "Missing first crossing")
        if hit[1] == prev:
            require(row["first"] == row["position"], "Changed point on tie")
    else:
        require(row["first"] is None, "Spurious crossing")


def validate(sessions, diagnostics):
    gate(diagnostics)
    key = digest(diagnostics)
    series = sessions[0].get("series") if sessions else None
    require(series in (None, p.REPEAT), "Unknown series")
    for result, (size, session) in zip(
        sessions, product(w.SIZES, p.SESSIONS), strict=True
    ):
        require("failure" not in result, "Failed session")
        require(result.get("series") == series, "Mixed series")
        require(
            (result["size"], result["session"]) == (size, session)
            and result["diagnostics"] == key,
            "Wrong session or profile",
        )
        require(
            (result["target"], result["horizon"], result["threads"])
            == (p.TARGET[size], p.HORIZON, p.THREADS[size]),
            "Changed protocol",
        )
        require(result["blas"] == sessions[0]["blas"], "Mixed BLAS versions")
        for row, expected in zip(
            result["rows"],
            p.schedule(size, session, repeat=series == p.REPEAT),
            strict=True,
        ):
            require(
                (row["block"], row["method"], row["seed"]) == expected, "Wrong schedule"
            )
            validate_row(row, size)
        if series == p.REPEAT:
            validate_pairs(result)


def save(path, items):
    # One row per line keeps the archive diffable and portable.
    def pack(row):
        return json.dumps(row, allow_nan=False, separators=(",", ":"))

    lines = []
    for item in items:
        header = pack({k: v for k, v in item.items() if k not in ("rows", "pairs")})
        arrays = []
        for field in ("rows", "pairs"):
            if field in item:
                body = ",\n".join(pack(r) for r in item[field])
                arrays.append(f'"{field}":[\n{body}\n]')
        lines.append(header[:-1] + "," + ",".join(arrays) + "}")
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write("[\n" + ",\n".join(lines) + "\n]\n")


def freeze(directory):
    sessions = [
        read(directory / f"{size}-{session}.json")
        for size, session in product(w.SIZES, p.SESSIONS)
    ]
    validate(sessions, read(directory / "profile.json"))
    for entry in sessions:
        size = entry["size"]
        data = w.load(directory, size)
        require(w.identity(data) == p.VALIDATION[size], "Wrong inputs")
        for row in entry["rows"]:
            require(
                w.check(row["position"], data)["loss"] == row["loss"],
                "Inconsistent search result",
            )
            hit = first(row, size)
            if hit:
                require(
                    w.check(row["first"], data)["loss"] == hit[1],
                    "Inconsistent first crossing",
                )
    save(directory / "measurements.json", sessions)
    print("Frozen", digest(sessions))


def baselines(size):
    pilot = read(DATA / "pilot.json")[size]
    idx = int(np.argmin(pilot["single"]))
    return {"uniform": np.zeros(w.DIM), "single": 2 * np.eye(w.DIM)[idx] - 1}


def score(directory):
    sessions = read(directory / "measurements.json")
    validate(sessions, read(directory / "profile.json"))
    key = digest(sessions)
    w.prepare(w.SOURCE, directory, split="test")
    output = []
    for size in w.SIZES:
        data = w.load(directory, size, "test")
        fixed = {name: w.check(x, data) for name, x in baselines(size).items()}
        results = []
        for session in sessions:
            if session["size"] != size:
                continue
            for row in session["rows"]:
                results.append(
                    dict(
                        seed=row["seed"],
                        final=w.check(row["position"], data),
                        first=w.check(row["first"], data) if row["first"] else None,
                    )
                )
        output.append(
            dict(
                size=size,
                inputs=w.identity(data),
                measurements=key,
                baselines=fixed,
                rows=results,
            )
        )
    check_scores(sessions, output)
    save(directory / "holdout.json", output)


def check_loss(value, n):
    hits, strong = value["hits"], value["strong"]
    require(
        all(type(i) is int and 0 <= i <= n for i in (hits, strong))
        and value["loss"] == 20 * (n - hits) + 3 * strong,
        "Invalid holdout loss",
    )


def check_scores(sessions, holdout):
    key = digest(sessions)
    for panel, size in zip(holdout, w.TEST, strict=True):
        require(panel["size"] == size and panel["measurements"] == key, "Stale holdout")
        require(panel["inputs"] == TEST_INPUTS[size], "Wrong test panel")
        n = w.TEST[size]
        require(set(panel["baselines"]) == set(baselines(size)), "Missing baselines")
        for value in panel["baselines"].values():
            check_loss(value, n)
        rows = [r for s in sessions if s["size"] == size for r in s["rows"]]
        for r, v in zip(rows, panel["rows"], strict=True):
            require(
                v["seed"] == r["seed"] and (r["first"] is None) == (v["first"] is None),
                "Wrong holdout pairing",
            )
            check_loss(v["final"], n)
            if v["first"] is not None:
                check_loss(v["first"], n)
                if r["first"] == r["position"]:
                    require(v["first"] == v["final"], "Inconsistent holdout scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "score"))
    args = parser.parse_args()
    (freeze if args.command == "freeze" else score)(w.CACHE)
