"""Reconstruct the HAR pilot decision from the frozen files without model fitting."""

import argparse
import json
from math import fsum
from pathlib import Path
from statistics import median

import numpy as np

from .model import ARCHIVE, DEV, GROUPS, TRANSFER, require
from .pilot import CONTROLS, LIMIT, key, load
from .search import BUDGET, METHODS, population, probes, schedule

DATA = Path(__file__).parent / "data"


def read(path):
    require(not (path / "partial.json.gz").exists(), "Incomplete pilot")
    pin = (path / "selection.sha256").read_text().strip()
    package, log = load(path, pin)
    out = json.loads((path / "transfer.json").read_bytes())
    require(out["selection"] == pin, "Transfer selection mismatch")
    return package, log, out


def audit(package, log, out):
    info, runs, checks = package["details"], package["runs"], out["checks"]
    require(
        info["archive"] == ARCHIVE
        and info["groups"] == list(map(list, GROUPS))
        and tuple(info["transfer"]) == TRANSFER,
        "Unexpected design",
    )
    require(
        0 < info["projection"] <= LIMIT and 0 < out["elapsed"] <= LIMIT, "Time budget"
    )
    count = 0
    for counts, people in [(info["counts"], DEV), (out["counts"], TRANSFER)]:
        require(set(counts) == set(map(str, people)), "Subject mismatch")
        for values in counts.values():
            require(len(values) == 6 and min(values) > 0, "Missing class")
            count += sum(values)
    require(count == 7352, "Row count")
    expected = [(m, d, -1) for m, d in CONTROLS]
    expected.extend((m, d, p) for p in range(6) for m, d in schedule(p))
    require(
        [(r["method"], r["d"], r["pair"]) for r in runs] == expected, "Search schedule"
    )
    require(checks.keys() == package["selected"].keys(), "Missing checks")
    offset = 0
    for r in runs:
        m, d, n = r["method"], r["d"], r["n"]
        rows = log[offset : offset + n]
        require(
            offset == r["first"] and len(rows) == n and r["seconds"] > 0, "Trace length"
        )
        x = np.array([a["x"] for a in rows])
        folds = np.array([a["folds"] for a in rows])
        require(
            x.shape == (n, d)
            and (abs(x) <= 1).all()
            and folds.shape == (n, 3)
            and np.isfinite(folds).all()
            and (folds >= 0).all(),
            "Invalid trial",
        )
        losses = [fsum(a["folds"]) / 3 for a in rows]
        require(
            r["index"] == offset + int(np.argmin(losses)) and r["cv"] == min(losses),
            "Incorrect winner",
        )
        if m in METHODS:
            require(
                n == BUDGET and x[:10].tobytes() == population(r["pair"], d).tobytes(),
                "Budget or initial points",
            )
        elif m == "Grid":
            require(np.array_equal(x[:, 0], np.linspace(-1, 1, 9)), "Grid")
        elif m == "Sensitivity":
            require(np.array_equal(x, list(probes())), "Probes")
        else:
            gradients = np.array([a["grad"] for a in rows])
            require(
                0 < n <= BUDGET
                and not x[0].any()
                and gradients.shape == x.shape
                and np.isfinite(gradients).all(),
                "Gradient control",
            )
        offset += n
    require(offset == len(log), "Extra calls")
    for name, row in checks.items():
        require(row["index"] == package["selected"][name], "Wrong transfer point")
        require(set(row["subjects"]) == set(map(str, TRANSFER)), "Transfer subjects")
        people = np.array(list(row["subjects"].values()))
        require(
            people.shape == (6, 2)
            and np.isfinite(people).all()
            and (people >= 0).all()
            and (people[:, 1] <= 1).all()
            and 0 <= row["accuracy"] <= 1
            and row["seconds"] > 0
            and abs(row["loss"] - people[:, 0].mean()) < 1e-12,
            "Bad transfer metrics",
        )
    require(checks["Center"]["loss"] > 0, "Zero center")


def sensitivity(log):
    scores = np.array([fsum(r["folds"]) / 3 for r in log[:204]]).reshape(4, 51)
    require(scores[0, 0] > 0, "Zero validation center")
    changes = abs(scores[:, 1:] - scores[:, :1]).max(0) / scores[0, 0]
    active = int(sum(changes >= 0.0001))
    fraction = float(sum(sorted(changes)[-5:]) / sum(changes)) if changes.any() else 1.0
    return active, fraction


def decide(low, high, tpe10, tpe50, center, grid, accuracy_gap, dominated, valid_axes):
    """All differences normalized to percentage points of center loss."""
    gain10 = 100 * (tpe10 - low) / center
    gain50 = 100 * (tpe50 - high) / center
    delta = gain50 - gain10
    success = (gain50 > 1) & (delta > 0.5)
    own = median(100 * (low - high) / center)
    simple = median(100 * (grid - high) / center)
    proceed = (
        valid_axes
        and sum(success) >= 4
        and own >= 1
        and simple >= 1
        and accuracy_gap >= -0.5
        and not dominated
    )
    return gain10, gain50, delta, success, own, simple, proceed


def report(package, log, out):
    audit(package, log, out)
    checks = out["checks"]
    info = package["details"]
    runs = {key(r): r for r in package["runs"]}
    shared = info["setup"] + out["setup"]
    grid, center = checks["Grid-1--1"], checks["Center"]
    active, share = sensitivity(log)

    def vector(m, d, field="loss"):
        return np.array([checks[f"{m}-{d}-{p}"][field] for p in range(6)])

    def times(names):
        return median(shared + runs[k]["seconds"] + checks[k]["seconds"] for k in names)

    def names(m, d):
        return [f"{m}-{d}-{p}" for p in (range(6) if m in METHODS else [-1])]

    lines = [
        "# HAR pilot measurements",
        "",
        f"{len(log)} validation calls ({3 * len(log)} fold evaluations), {len(checks)} transfer checks, "
        f"{out['elapsed']:.2f} s total. First-block projection {info['projection']:.2f} s.",
        f"Sensitivity: {active}/50 active, top five share {100 * share:.2f}%.",
        "",
        "Medians across six starts for the black-box methods. Controls use one run.",
        f"Standalone estimates include shared preparation ({shared:.3f} s), in-memory logging, search and transfer.",
        "The full pilot also pays for diagnostics and writing and checking the archive.",
        "Repeats count duplicate calls within runs, summed across starts.",
        "",
        "| Method | d | CV loss | Transfer loss | Balanced accuracy | Solver s | Standalone s | Repeats |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Center | 1 | {sum(log[center['index']]['folds']) / 3:.6f} | {center['loss']:.6f} | "
        f"{100 * center['accuracy']:.3f}% | included in grid | — | — |",
    ]
    for m, d in [
        ("Grid", 1),
        *((m, d) for d in (10, 50) for m in (*METHODS, "LBFGSB")),
    ]:
        keys = names(m, d)
        repeat = 0
        for k in keys:
            r = runs[k]
            rows = log[r["first"] : r["first"] + r["n"]]
            repeat += len(rows) - len({tuple(a["x"]) for a in rows})
        lines.append(
            f"| {m} | {d} | {median(runs[k]['cv'] for k in keys):.6f} | "
            f"{median(checks[k]['loss'] for k in keys):.6f} | "
            f"{100 * median(checks[k]['accuracy'] for k in keys):.3f}% | "
            f"{median(runs[k]['seconds'] for k in keys):.4f} | {times(keys):.4f} | {repeat} |"
        )
    for m in ("ACO", "GWO"):
        low, high = vector(m, 10), vector(m, 50)
        gap = 100 * (median(vector(m, 50, "accuracy")) - grid["accuracy"])
        dominated = median(high) > checks["LBFGSB-50--1"]["loss"] and times(
            names(m, 50)
        ) > times(names("LBFGSB", 50))
        g10, g50, delta, ok, own, simple, proceed = decide(
            low,
            high,
            vector("TPE", 10),
            vector("TPE", 50),
            center["loss"],
            grid["loss"],
            gap,
            dominated,
            active >= 25 and share <= 0.8,
        )
        lines.extend(
            [
                "",
                f"## {m} · {'Eligible' if proceed else 'Stop'}",
                "",
                f"Joint successes {sum(ok)}/6. Median paired reductions in units of center loss: "
                f"{own:+.3f}% vs own 10D, {simple:+.3f}% vs grid.",
                f"Accuracy vs grid {gap:+.3f} pp. Dominated by 50D gradient control: {dominated}.",
                "",
                "| Pair | G(10) | G(50) | Difference (pp) | Joint success |",
                "|---:|---:|---:|---:|---|",
            ]
        )
        for i in range(6):
            lines.append(
                f"| {i} | {g10[i]:+.3f}% | {g50[i]:+.3f}% | {delta[i]:+.3f} | {bool(ok[i])} |"
            )
        lines.append(
            f"| Median | {median(g10):+.3f}% | {median(g50):+.3f}% | {median(delta):+.3f} | |"
        )
    lines.extend(
        [
            "",
            "## Per-person transfer loss",
            "",
            "| Person | Center | Grid | ACO 50 | GWO 50 | TPE 50 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for p in sorted(TRANSFER):
        groups = [
            ["Center"],
            ["Grid-1--1"],
            *[names(m, 50) for m in ("ACO", "GWO", "TPE")],
        ]
        values = [
            median(checks[k]["subjects"][str(p)][0] for k in keys) for keys in groups
        ]
        lines.append(f"| {p} | " + " | ".join(f"{v:.6f}" for v in values) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=DATA)
    print(report(*read(parser.parse_args().data)), end="")
