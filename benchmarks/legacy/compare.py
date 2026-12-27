"""Paired, fixed-budget CPU controls for the individual-update algorithms."""

import argparse
import json
import math
import platform
from pathlib import Path

import numpy as np

import hyponic as hp

METHODS = (hp.Random, hp.SA, hp.ABC, hp.ACO, hp.GWO, hp.CS)
CASES = ("Quadratic", "Rosenbrock", "Rastrigin", "Negative L1")
SEEDS = range(100, 124)
POPULATION = 12
BUDGET = 121
TARGET = np.array([-2, 1, 0.5, 3, -1.5])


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


def start(seed):
    return np.random.default_rng(seed).uniform(-5, 5, (POPULATION, len(TARGET)))


def check_point(point):
    if point.shape != TARGET.shape or not np.all(np.abs(point) <= 5):
        raise ValueError("Invalid point or bounds violation")


def run(method, case, seed):
    trace = []

    def measure(x):
        check_point(x)
        score = float(objective(case, x))
        trace.append((x.copy(), score))
        return score

    solver = method(
        epoch=BUDGET, population_size=POPULATION, seed=seed, max_evals=BUDGET
    )
    problem = dict(
        lb=[-5] * 5, ub=[5] * 5, minmax="max" if case == "Negative L1" else "min"
    )
    point, result = solver.solve(dict(problem, fit_func=measure))
    if len(trace) != BUDGET or solver.n_evals != BUDGET or solver.n_failures:
        raise ValueError("Call budget or failure mismatch")
    points = [x for x, _ in trace]
    if not np.array_equal(points[:POPULATION], start(seed)):
        raise ValueError("Different initial population")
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


def validate(rows):
    """Check completeness, paired starts and winning scores on report replay."""
    expected = {(c, m.__name__, s) for c in CASES for m in METHODS for s in SEEDS}
    for row in rows:
        key = row["case"], row["method"], row["seed"]
        if key not in expected:
            raise ValueError("Duplicate or unknown run")
        expected.remove(key)
        if row["calls"] != BUDGET or not POPULATION <= row["unique"] <= BUDGET:
            raise ValueError("Incorrect counts")
        point = np.asarray(row["point"])
        check_point(point)
        case = row["case"]
        initial = min(abs(objective(case, x)) for x in start(row["seed"]))
        if not math.isclose(initial, row["initial"], rel_tol=1e-12):
            raise ValueError("Initial score mismatch")
        if (
            not math.isclose(row["score"], objective(case, point), rel_tol=1e-12)
            or abs(row["score"]) > row["initial"]
        ):
            raise ValueError("Invalid best score")
    if expected:
        raise ValueError("Missing runs")


def summarize(rows):
    validate(rows)
    data = {(r["case"], r["method"], r["seed"]): r for r in rows}
    for case in CASES:
        baseline = np.array([abs(data[case, "Random", s]["score"]) for s in SEEDS])
        for method in METHODS:
            group = [data[case, method.__name__, s] for s in SEEDS]
            scores = np.array([abs(row["score"]) for row in group])
            wins = np.count_nonzero(scores < baseline)
            ties = np.count_nonzero(scores == baseline)
            losses = len(SEEDS) - wins - ties
            yield (
                case,
                method.__name__,
                np.percentile(scores, [25, 50, 75]),
                (wins, ties, losses),
                np.median([r["unique"] for r in group]),
            )


def report(rows, out):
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
        f'<text x="24" y="31" font-size="18" font-weight="bold">Paired results against Random · {len(SEEDS)} seeds</text>',
    ]
    colors = ("#087568", "#bdc7d4", "#bc4c27")
    for j, label in enumerate(("Wins", "Ties", "Losses")):
        x = 490 + j * 80
        svg.append(
            f'<rect x="{x}" y="19" width="13" height="13" fill="{colors[j]}"/><text x="{x + 18}" y="31" font-size="14">{label}</text>'
        )
    for case, method, (q1, median, q3), counts, unique in summarize(rows):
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
                width = 216 * count / len(SEEDS)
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
