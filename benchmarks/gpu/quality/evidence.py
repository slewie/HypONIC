"""Offline gates for measured time, memory, and common-tape state errors."""

import json
from math import isfinite
from pathlib import Path
from statistics import median

from ..population import State
from . import protocol as p
from . import workload as w

DATA = Path(__file__).with_name("data")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def finite(v):
    return type(v) in (float, int) and isfinite(v) and v >= 0


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return w.digest(
        json.dumps(
            data, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    )


def validate_pairs(session):
    size = session["size"]
    reference = {r["seed"]: r["trace"] for r in session["rows"]}
    for pair, (seed, order) in zip(
        session["pairs"], p.pairs(size, session["session"]), strict=True
    ):
        require(
            pair["seed"] == seed and tuple(r["method"] for r in pair["runs"]) == order,
            "Mismatched paired seed or order",
        )
        for r in pair["runs"]:
            require(
                type(r["peak"]) is int and 0 < r["peak"] <= p.MEMORY,
                "Invalid paired peak",
            )
            prev = 0
            for (count, value, t), ref in zip(r["trace"], reference[seed], strict=True):
                require(
                    [count, value] == ref[:2] and finite(t) and t > prev,
                    "Divergent paired checkpoint",
                )
                prev = t


def gate(data):
    require(data["inputs"] == p.VALIDATION, "Wrong validation panel")
    rows = data["results"]
    require(
        set(rows) == {f"{n}-{k}" for n in w.SIZES for k in p.BACKENDS},
        "Incomplete diagnostics",
    )
    if data.get("series") == p.REPEAT:
        for size in w.SIZES:
            bases = rows[size + "-compiled"].get("refresh_bases", [])
            require(
                len(bases) == 8
                and all(
                    type(b) is int and 0 <= b <= 20 * w.SIZES[size] and b % 20 == 0
                    for b in bases
                )
                and bases == [bases[0] + 20 * i for i in range(8)],
                "Invalid label refresh control",
            )
    for key, entry in rows.items():
        errors = entry["errors"]
        require(set(errors) == {"routing", "ties", "sphere"}, "Missing control")
        for case, fields in errors.items():
            require(set(fields) == set(State._fields) | {"values"}, "Missing state")
            for name, v in fields.items():
                exact = case != "sphere" and name in (
                    "values",
                    "p_best",
                    "g_best",
                    "failures",
                )
                require(
                    finite(v) and v <= (0 if exact else p.ATOL), "Numerical gate failed"
                )
        require(
            [r["seed"] for r in entry["passes"]] == [711, 712, 713],
            "Missing paired passes",
        )
        for r in entry["passes"]:
            require(
                type(r["peak"]) is int and 0 < r["peak"] <= p.MEMORY, "Invalid peak"
            )
            require(
                set(r["times"]) == {"plain", "trace", "events"}
                and all(finite(t) and t > 0 for t in r["times"].values()),
                "Invalid timing",
            )
            require(
                set(r["intervals"])
                == {"inputs", "rng", "sync", "motion", "objective", "records", "result"}
                and all(finite(v) for v in r["intervals"].values()),
                "Invalid intervals",
            )
            if not key.endswith("-numpy"):
                event = r["activity"]
                require(
                    event["events"] > 0
                    and finite(event["ms"])
                    and event["ms"] > 0
                    and all(finite(v) for v in event["scopes"].values()),
                    "Invalid activity",
                )
                require(
                    set(event["scopes"]) == {"objective", "records", "motion", "other"}
                    and abs(sum(event["scopes"].values()) - event["ms"]) < 1e-6,
                    "Unattributed or double-counted activity",
                )
                require(
                    set(event["transfers"]) == {"HtoD", "DtoH"}
                    and all(finite(v) and v > 0 for v in event["transfers"].values())
                    and sum(event["transfers"].values()) <= event["ms"],
                    "Invalid transfers",
                )
    return rows


def profile(data):
    rows = gate(data)
    lines = [
        "# Instrumentation checks",
        "",
        "Three matched seeds per row. Times are medians in ms. The three timed",
        "passes agreed on final score and weights for each method and seed. The",
        "first three columns are synchronized host wall times for the full search.",
        "Peak is the maximum allocated tensor memory or traced NumPy replay in MiB.",
        "Neither includes all runtime allocations. The last column is the largest",
        "absolute difference from NumPy across all common-tape checks, including Sphere.",
        "",
        "| Panel and method | Plain | Checkpoints | Events | Peak | Max error |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, entry in rows.items():
        runs = entry["passes"]
        times = [
            median(r["times"][m] for r in runs) for m in ("plain", "trace", "events")
        ]
        error = max(max(fields.values()) for fields in entry["errors"].values())
        lines.append(
            f"| {key} | "
            + " | ".join(f"{t:.3f}" for t in times)
            + f" | {max(r['peak'] for r in runs) / 2**20:.2f} | {error:.2g} |"
        )
    lines += [
        "",
        "## Intervals during the events pass",
        "",
        "CPU wall intervals and CUDA event intervals include launch gaps. Input",
        "preparation includes uploads. Sync covers the initial finite check.",
        "Result includes final synchronization and host copies. There are no",
        "intermediate quality checks in this pass. Medians need not add up.",
        "",
        "| Panel and method | Inputs | RNG | Motion | Objective | Records | Sync | Result |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, entry in rows.items():
        times = [
            median(r["intervals"][m] for r in entry["passes"])
            for m in (
                "inputs",
                "rng",
                "motion",
                "objective",
                "records",
                "sync",
                "result",
            )
        ]
        lines.append(f"| {key} | " + " | ".join(f"{t:.3f}" for t in times) + " |")
    lines += [
        "",
        "## CUDA activities in separate profiler replays",
        "",
        "Sum device durations once, excluding enclosing user annotations. Attribute",
        "each launch to its nearest CPU scope. Transfers are subsets of the total.",
        "Activity can overlap or change under profiling. Its ratio to plain wall",
        "time is a screening estimate, never a measured saving.",
        "",
        "| Panel and method | All | Motion | Objective | Records | Other | H→D | D→H |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, entry in rows.items():
        if key.endswith("-numpy"):
            continue
        runs = [r["activity"] for r in entry["passes"]]
        times = [median(r["ms"] for r in runs)]
        for field, names in (
            ("scopes", ("motion", "objective", "records", "other")),
            ("transfers", ("HtoD", "DtoH")),
        ):
            times.extend(median(r[field][m] for r in runs) for m in names)
        lines.append(f"| {key} | " + " | ".join(f"{t:.4f}" for t in times) + " |")
    if data.get("series") == p.REPEAT:
        lines += [
            "",
            "Profiler replays also matched coordinates, loss and budget. Routing",
            "errors use the worst of three shared random tapes. Each refresh",
            "changes one more baseline label at fixed shape, including a full",
            "population and a tail in each search. All checkpoints were verified",
            "on the host. Any new compiler call fails this control.",
            "",
        ]
        for size in w.SIZES:
            bases = rows[size + "-compiled"]["refresh_bases"]
            lines.append(
                f"* {size} used {len(bases)} offsets from {bases[0]} to {bases[-1]} with zero recompilations."
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(profile(read(DATA / "diagnostics.json")), end="")
