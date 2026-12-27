"""Repeat the archived design and run a separate paired study with fresh starts."""

import argparse
import json
import math
import platform
from pathlib import Path

import numpy as np

import hyponic as hp
from benchmarks.legacy import compare

PRIMARY = compare.Design(seeds=range(20000, 20048), split=True)
DESIGNS = {
    "matched": compare.ORIGINAL,
    "split": compare.Design(split=True),
    "short": compare.Design(budget=120, split=True),
    "long": compare.Design(budget=132, split=True),
    "translated": compare.Design(shift=10, split=True),
    "fresh": PRIMARY,
}
ARCHIVE = Path(__file__).with_name("runs.jsonl")


def collect(out):
    rows = []
    for name, design in DESIGNS.items():
        subset = [
            compare.run(method, case, seed, design)
            for case in compare.CASES
            for seed in design.seeds
            for method in compare.METHODS
        ]
        compare.validate(subset, design)
        rows.extend(dict(r, series=name) for r in subset)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        hyponic=hp.__version__,
        population=compare.POPULATION,
        methods=[m.__name__ for m in compare.METHODS],
        cases=compare.CASES,
        tail_seed=["seed", "method_index", 793],
        series={
            name: dict(
                first_seed=d.seeds.start,
                last_seed=d.seeds.stop - 1,
                shift=d.shift,
                split=d.split,
                max_evals=d.budget,
                epoch=d.budget,
            )
            for name, d in DESIGNS.items()
        },
    )
    (out / "environment.json").write_text(
        json.dumps(env, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    with (out / "runs.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def read_series(source):
    groups = {name: [] for name in DESIGNS}
    with source.open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("series"), str)
                or item["series"] not in groups
            ):
                raise ValueError("Unknown series")
            name = item.pop("series")
            groups[name].append(item)
    return groups


def sign_test(wins, losses):
    """Two-sided exact test under equal conditional win/loss probabilities."""
    n = wins + losses
    if not n:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**n)


def holm(pvalues):
    adjusted = [0.0] * len(pvalues)
    largest = 0.0
    for i, index in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        largest = max(largest, pvalues[index] * (len(pvalues) - i))
        adjusted[index] = min(1.0, largest)
    return adjusted


def comparisons(data, design):
    return [r for r in compare.paired(data, design) if r["method"] != "Random"]


def primary_tests(data):
    results = comparisons(data, PRIMARY)
    for row in results:
        wins, _, losses = row["counts"]
        row["p"] = sign_test(wins, losses)
    for row, adjusted in zip(results, holm([r["p"] for r in results])):
        row["adjusted"] = adjusted
    return results


def record_summary(records):
    """Separate descriptive totals for each panel, with no pooled p-values."""
    totals = []
    for method in compare.METHODS[1:]:
        counts = [r["counts"] for r in records if r["method"] == method.__name__]
        totals.append("/".join(str(sum(column)) for column in zip(*counts)))
    return " | ".join(totals)


def wolf_comparison(archive, matched):
    """Compare schedules directly on the same starts, without a third solver."""
    yield "## GWO before and after the schedule change"
    yield ""
    yield "Median gaps use the same 24 starts. W/T/L compares the new solver directly to the archived one."
    yield ""
    yield "| Objective | Archive | Matched | W/T/L |"
    yield "| --- | ---: | ---: | ---: |"
    for case in compare.CASES:
        old, new = (
            np.array(
                [abs(records[case, "GWO", seed]["score"]) for seed in compare.SEEDS]
            )
            for records in (archive, matched)
        )
        w, t, lost = compare.outcomes(new, old)
        yield f"| {case} | {np.median(old):.5g} | {np.median(new):.5g} | {w}/{t}/{lost} |"


def analyze(source, out):
    groups = read_series(source)
    controls = {}
    archive = compare.validate(
        [json.loads(s) for s in ARCHIVE.read_text(encoding="utf-8").splitlines()]
    )
    controls["archive"] = comparisons(archive, compare.ORIGINAL)
    for name, design in DESIGNS.items():
        data = compare.validate(groups[name], design)
        if name == "matched":
            schedule = list(wolf_comparison(archive, data))
        if name == "fresh":
            tests = primary_tests(data)
        controls[name] = tests if name == "fresh" else comparisons(data, design)
    lines = [
        "# Repeated comparison with Random",
        "",
        "[Fresh-start quartiles and chart](results.md)",
        "",
        "## Fresh starts",
        "",
        "48 paired starts per objective, 121 calls each. Lower gaps are better. Ratio is the median of the per-seed ratios of solver gap to Random gap. W/T/L counts wins, ties and losses.",
        "",
        "Two-sided exact sign tests exclude ties. Holm adjusts across the 20 comparisons below. The decision threshold is 0.05.",
        "",
        "| Objective | Method | W/T/L | Ratio | Exact p | Holm p |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in tests:
        wins, ties, losses = row["counts"]
        effect = "undefined" if row["ratio"] is None else f"{row['ratio']:.5g}"
        lines.append(
            f"| {row['case']} | {row['method']} | {wins}/{ties}/{losses} | {effect} | {row['p']:.5g} | {row['adjusted']:.5g} |"
        )
    lines += [
        "",
        "## Descriptive totals by design",
        "",
        "The same seeds recur across four objectives. These totals count outcomes only. The archive and matched panels use the same starts and Random draws before and after the fixes.",
        "",
        "| Panel | Pairs per solver | SA | ABC | ACO | GWO | CS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, records in controls.items():
        n = sum(sum(r["counts"]) for r in records if r["method"] == "SA")
        lines.append(f"| {name} | {n} | {record_summary(records)} |")
    lines += [
        "",
        *schedule,
        "",
        "## Sensitivity by objective",
        "",
        "Each cell gives W/T/L against Random. The last column shows the median number of distinct points evaluated by GWO, including initialization.",
        "",
    ]
    for case in compare.CASES:
        lines += [
            f"### {case}",
            "",
            "| Panel | SA | ABC | ACO | GWO | CS | GWO unique |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, records in controls.items():
            subset = [r for r in records if r["case"] == case]
            unique = next(r["unique"] for r in subset if r["method"] == "GWO")
            lines.append(f"| {name} | {record_summary(subset)} | {unique:g} |")
        lines.append("")
    compare.report(groups["fresh"], out, PRIMARY)
    (out / "analysis.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--source", type=Path, help="Replay a repeat runs.jsonl instead of searching"
    )
    args = parser.parse_args()
    if args.out.resolve() == ARCHIVE.parent.resolve():
        parser.error(
            "Choose a separate output directory to preserve the original comparison"
        )
    if args.source is None:
        collect(args.out)
    analyze(args.source or args.out / "runs.jsonl", args.out)


if __name__ == "__main__":
    main()
