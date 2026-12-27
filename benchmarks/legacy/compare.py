"""Paired, fixed-budget CPU controls for the individual-update algorithms."""

import argparse
import json
import math
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import hyponic as hp

METHODS = (hp.Random, hp.SA, hp.ABC, hp.ACO, hp.GWO, hp.CS)
CASES = ("Quadratic", "Rosenbrock", "Rastrigin", "Negative L1")
SEEDS = range(100, 124)
POPULATION = 12
BUDGET = 121
TARGET = np.array([-2, 1, 0.5, 3, -1.5])


@dataclass(frozen=True)
class Design:
    seeds: range = SEEDS
    budget: int = BUDGET
    shift: int = 0
    split: bool = False


ORIGINAL = Design()


def objective(case, point):
    delta = point - TARGET
    if case == "Quadratic":
        return np.sum(delta**2 * [1, 10, 100, 1000, 10000])
    if case == "Rosenbrock":
        z = delta + 1
        return np.sum(100 * (z[1:] - z[:-1] ** 2) ** 2 + delta[:-1] ** 2)
    if case == "Rastrigin":
        return np.sum(delta**2 + 20 * np.sin(np.pi * delta) ** 2)
    if case == "Negative L1":
        return -np.sum(np.abs(delta))
    raise ValueError(f"Unknown objective {case}")


def start(seed, design=ORIGINAL):
    return np.random.default_rng(seed).uniform(
        design.shift - 5, design.shift + 5, (POPULATION, len(TARGET))
    )


def tail_rng(seed, method):
    return np.random.default_rng(
        np.random.SeedSequence([seed, METHODS.index(method), 793])
    )


def random_points(seed, design=ORIGINAL):
    """Reconstruct the full baseline independently of the optimizer."""
    lo, hi = design.shift - 5, design.shift + 5
    if not design.split:
        return np.random.default_rng(seed).uniform(lo, hi, (design.budget, len(TARGET)))
    tail = tail_rng(seed, hp.Random).uniform(
        lo, hi, (design.budget - POPULATION, len(TARGET))
    )
    return np.vstack((start(seed, design), tail))


def check_point(point, design=ORIGINAL):
    if point.shape != TARGET.shape or not np.all(np.abs(point - design.shift) <= 5):
        raise ValueError("Invalid point or bounds violation")


def run(method, case, seed, design=ORIGINAL):
    trace = []
    solver = method(
        epoch=design.budget,
        population_size=POPULATION,
        seed=seed,
        max_evals=design.budget,
    )

    def measure(x):
        check_point(x, design)
        score = float(objective(case, x - design.shift))
        trace.append((x.copy(), score))
        if design.split and len(trace) == POPULATION:
            # All six solvers draw the full population before the first call.
            # Switch once, before the first proposal, in this benchmark only.
            solver.rng = tail_rng(seed, method)
        return score

    problem = dict(
        lb=[design.shift - 5] * len(TARGET),
        ub=[design.shift + 5] * len(TARGET),
        minmax="max" if case == "Negative L1" else "min",
    )
    point, result = solver.solve(dict(problem, fit_func=measure))
    if (
        len(trace) != design.budget
        or solver.n_evals != design.budget
        or solver.n_failures
    ):
        raise ValueError("Call budget or failure mismatch")
    points = [x for x, _ in trace]
    if not np.array_equal(points[:POPULATION], start(seed, design)):
        raise ValueError("Different initial population")
    if method is hp.Random and not np.array_equal(points, random_points(seed, design)):
        raise ValueError("Different Random trajectory")
    # The optimum is zero for all four cases, including maximization.
    expected, best = min(trace, key=lambda row: abs(row[1]))
    if result != best or not np.array_equal(expected, point):
        raise ValueError("Returned pair differs from the first best observation")
    return dict(
        case=case,
        method=method.__name__,
        seed=seed,
        calls=len(trace),
        unique=len({tuple(x) for x in points}),
        initial=min(abs(v) for _, v in trace[:POPULATION]),
        point=point.tolist(),
        score=float(result),
    )


def _number(value):
    if type(value) not in (int, float):
        raise ValueError("Expected a numeric field")
    try:
        x = float(value)
    except OverflowError as exc:
        raise ValueError("Number outside float64 range") from exc
    if not math.isfinite(x):
        raise ValueError("Expected a finite number")
    return x


def validate(rows, design=ORIGINAL):
    """Validate the archive and return fresh scores for all comparisons."""
    expected = {
        (c, m.__name__, s) for c in CASES for m in METHODS for s in design.seeds
    }
    data = {}
    fields = {"case", "method", "seed", "calls", "unique", "initial", "point", "score"}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != fields:
            raise ValueError("Unexpected run fields")
        if any(type(row[k]) is not int for k in ("seed", "calls", "unique")):
            raise ValueError("Seed and counts must be integers")
        case, method, seed = key = row["case"], row["method"], row["seed"]
        if (
            not isinstance(case, str)
            or not isinstance(method, str)
            or key not in expected
        ):
            raise ValueError("Duplicate or unknown run")
        expected.remove(key)
        if (
            row["calls"] != design.budget
            or not POPULATION <= row["unique"] <= design.budget
        ):
            raise ValueError("Incorrect counts")
        if not isinstance(row["point"], list):
            raise ValueError("Expected a point")
        point = np.array([_number(x) for x in row["point"]])
        check_point(point, design)
        initial_points = start(seed, design)
        first = min(
            initial_points, key=lambda x: abs(objective(case, x - design.shift))
        )
        initial = abs(float(objective(case, first - design.shift)))
        if not math.isclose(initial, _number(row["initial"]), rel_tol=1e-12):
            raise ValueError("Initial score mismatch")
        # Allow small platform differences in the file, never in the tie rule.
        score = float(objective(case, point - design.shift))
        if (
            not math.isclose(_number(row["score"]), score, rel_tol=1e-12)
            or abs(score) > initial
            or (abs(score) == initial and not np.array_equal(point, first))
        ):
            raise ValueError("Invalid best score or initial winner")
        if method == "Random":
            draws = random_points(seed, design)
            winner = min(draws, key=lambda x: abs(objective(case, x - design.shift)))
            if not np.array_equal(point, winner) or row["unique"] != len(
                {tuple(x) for x in draws}
            ):
                raise ValueError("Random record does not match the seeded draws")
        elif row["unique"] == POPULATION and abs(score) < initial:
            raise ValueError("An improvement requires a new point")
        data[key] = dict(row, score=score, initial=initial)
    if expected:
        raise ValueError("Missing runs")
    return data


def outcomes(scores, baseline):
    return tuple(
        int(np.count_nonzero(mask))
        for mask in (scores < baseline, scores == baseline, scores > baseline)
    )


def paired(data, design):
    """Match validated records on objective and seed before aggregation."""
    for case in CASES:
        ref = np.array([abs(data[case, "Random", s]["score"]) for s in design.seeds])
        for method in METHODS:
            name = method.__name__
            rows = [data[case, name, s] for s in design.seeds]
            scores = np.array([abs(r["score"]) for r in rows])
            yield dict(
                case=case,
                method=name,
                counts=outcomes(scores, ref),
                quartiles=np.percentile(scores, [25, 50, 75]),
                unique=float(np.median([r["unique"] for r in rows])),
                ratio=float(np.median(scores / ref)) if np.all(ref > 0) else None,
            )


def summarize(rows, design=ORIGINAL):
    for row in paired(validate(rows, design), design):
        yield row["case"], row["method"], row["quartiles"], row["counts"], row["unique"]


def report(rows, out, design=ORIGINAL):
    lines = [
        "# Paired results",
        "",
        "Smaller gaps are better. W/T/L counts compare each seed to Random. Unique counts are medians.",
        "",
        "![Paired wins, ties and losses](pairs.svg)",
        "",
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 456" font-family="sans-serif" fill="#192d42">',
        "<title>Wins, ties and losses against Random by objective</title>",
        '<rect width="760" height="456" fill="white"/>',
        f'<text x="24" y="31" font-size="18" font-weight="bold">Paired results against Random · {len(design.seeds)} seeds</text>',
    ]
    colors = ("#087568", "#bdc7d4", "#bc4c27")
    for j, label in enumerate(("Wins", "Ties", "Losses")):
        x = 490 + j * 80
        svg.append(
            f'<rect x="{x}" y="19" width="13" height="13" fill="{colors[j]}"/><text x="{x + 18}" y="31" font-size="14">{label}</text>'
        )
    for case, method, (q1, median, q3), counts, unique in summarize(rows, design):
        if method == "Random":
            lines += [
                f"## {case}",
                "",
                "| Method | Median gap | Q1 – Q3 | W/T/L | Unique |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            x = 24 + CASES.index(case) % 2 * 376
            y = 73 + CASES.index(case) // 2 * 196
            svg.append(
                f'<text x="{x}" y="{y}" font-size="16" font-weight="bold">{case}</text>'
            )
            label = "—"
        else:
            label = "/".join(map(str, counts))
            y += 28
            svg.append(f'<text x="{x}" y="{y}" font-size="14">{method}</text>')
            left = x + 47
            for count, color in zip(counts, colors):
                width = 216 * count / len(design.seeds)
                if width:
                    svg.append(
                        f'<rect x="{left:g}" y="{y - 13}" width="{width:g}" height="15" fill="{color}"/>'
                    )
                left += width
            svg.append(f'<text x="{x + 274}" y="{y}" font-size="14">{label}</text>')
        lines.append(
            f"| {method} | {median:.5g} | {q1:.5g} – {q3:.5g} | {label} | {unique:g} |"
        )
        if method == METHODS[-1].__name__:
            lines.append("")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    (out / "pairs.svg").write_text(
        "\n".join([*svg, "</svg>", ""]), encoding="utf-8", newline="\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--source", type=Path, help="Rebuild the report from runs.jsonl"
    )
    args = parser.parse_args()
    if args.out.resolve() == Path(__file__).parent.resolve():
        parser.error("Choose a separate output directory to preserve the archive")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.source:
        rows = [
            json.loads(line)
            for line in args.source.read_text(encoding="utf-8").splitlines()
        ]
    else:
        rows = [run(m, c, s) for c in CASES for s in SEEDS for m in METHODS]
        validate(rows)
        environment = dict(
            python=platform.python_version(),
            numpy=np.__version__,
            hyponic=hp.__version__,
            population=POPULATION,
            max_evals=BUDGET,
            epoch=BUDGET,
            seeds=list(SEEDS),
        )
        (args.out / "environment.json").write_text(
            json.dumps(environment, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        with (args.out / "runs.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    report(rows, args.out)


if __name__ == "__main__":
    main()
