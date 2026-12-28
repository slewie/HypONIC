"""Rebuild pilot decision and cost tables from archived calls without fitting."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from .audit import read
from .protocol import (
    ARCHIVE,
    BATCH,
    BUDGET,
    CANDIDATES,
    MAIN_LIMIT,
    METHODS,
    SECONDARY,
    SIZES,
    TASKS,
)
from .sensitivity import eligible, scenarios, practical_scenarios, practical_sizes


def seconds(controls):
    return sum(f["seconds"] for row in controls.values() for f in row["folds"])


def estimate(data, n):
    runs = data["runs"]
    ratio = max(
        1, data["ratio"] ** 2, seconds(data["calibration"]) / seconds(data["controls"])
    )
    calls = len(METHODS) * (BUDGET * n + 12 * sum(SECONDARY))
    refits = len(METHODS) * (n + 12 * len(SECONDARY)) + 2
    durations = [r["seconds"] for r in runs]
    per_call = sum(durations) / sum(len(r["rows"]) for r in runs)
    per_refit = mean(c["seconds"] for c in data["checks"].values())
    total = ratio * (calls * per_call + refits * per_refit) + seconds(
        data["calibration"]
    )
    return dict(
        calls=calls,
        folds=3 * (calls + 2),
        refits=refits,
        seconds=total * 1.25,
        factor=ratio,
        deadline=median(durations) * ratio,
    )


def describe(task, data, lines, *, historical=False):
    runs, checks = data["runs"], data["checks"]
    rows = [r for run in runs for r in run["rows"]]
    folds = [f for r in rows for f in r["folds"]]
    ms = [f["seconds"] * 1000 for f in folds]
    failures = sum(r["score"] is None for r in rows)
    costs = seconds(data["controls"]) + seconds(data["calibration"])
    checks_time = sum(c["seconds"] for c in checks.values())
    overhead = sum(r["seconds"] for r in runs) - sum(r["seconds"] for r in rows)
    lines.extend(
        [
            "",
            f"## {task.name}",
            "",
            f"{data['elapsed']:.2f} s elapsed. {len(rows)} search calls, {len(folds)} fold fits, "
            f"{failures} failed calls. Mean fit and prediction {mean(ms):.2f} ms "
            f"(median {median(ms):.2f}, range {min(ms):.2f}–{max(ms):.2f}). "
            f"Search overhead including logging {overhead:.2f} s. "
            f"The two controls on both CV panels cost {costs:.2f} s "
            f"({sum(len(c['folds']) for panel in ('controls', 'calibration') for c in data[panel].values())} fits). "
            f"{len(checks)} separate transfer fits cost {checks_time:.2f} s.",
            "",
        ]
    )
    reasons = []
    phase = "adaptive" if data["version"] == ARCHIVE else "feedback_ready"
    if data["probe"] is not None:
        lines.extend(
            [
                "Changed second-batch proposals after reversing synthetic start ranks "
                + ", ".join(f"{m} {n}/{BATCH}" for m, n in data["probe"].items())
                + ".",
                "",
            ]
        )
    for panel in ("controls", "calibration"):
        for name, c in data[panel].items():
            if c["score"] is None:
                reasons.append(f"{panel} {name} failed ({c['folds'][-1]['error']})")
    for (name, seed), check in checks.items():
        if check["error"]:
            reasons.append(f"Transfer failed for {name} seed {seed} ({check['error']})")
    for run in runs:
        if run["status"] == "no_start":
            reasons.append(f"No valid start for {run['method']} seed {run['seed']}")
    if not any((r["winner"] or 0) > BATCH for r in runs):
        reasons.append("No improvement after initialization")
    if len({r["score"] for r in rows if r["score"] is not None}) < 2:
        reasons.append("No variation in loss")
    if any(
        not any(r[phase] for r in run["rows"])
        for run in runs
        if run["method"] != "Random"
    ):
        reasons.append("No feedback-ready round in at least one search")

    def metric(x):
        if x is None:
            return "—"
        return f"{100 * x:.3f}%" if task.name == "digits" else f"{x:.4f}"

    lines.extend(
        [
            "| Method | CV loss | Transfer loss | Improved start | Post-start calls | Adaptive | Repeats | Search s, median [min, max] |"
            if historical
            else "| Method | CV loss | Transfer loss | Improved start | Post-start calls | Feedback ready | Unique / repeats | Search s, median [min, max] |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, row in data["controls"].items():
        lines.append(
            f"| {name} | {metric(row['score'])} | {metric(checks[name, None]['loss'])} | — | — | — | — | — |"
        )
    groups = defaultdict(list)
    for run in runs:
        groups[run["method"], len(run["rows"]), run["status"]].append(run)
    for method, calls, status in sorted(
        groups, key=lambda k: (METHODS.index(k[0]), k[1], k[2])
    ):
        subset = groups[method, calls, status]
        scores = [r["best"]["score"] for r in subset if r["best"] is not None]
        losses = [
            checks[method, r["seed"]]["loss"]
            for r in subset
            if (method, r["seed"]) in checks
            and checks[method, r["seed"]]["error"] is None
        ]
        times = [r["seconds"] for r in subset]
        improved = sum((r["winner"] or 0) > BATCH for r in subset)
        post = sum(len(r["rows"]) - BATCH for r in subset)
        ready = sum(c[phase] for r in subset for c in r["rows"])
        repeats = sum(
            len(r["rows"]) - len({tuple(c["params"].values()) for c in r["rows"]})
            for r in subset
        )
        counts = (
            repeats if historical else f"{calls * len(subset) - repeats} / {repeats}"
        )
        label = (
            method
            if historical
            else f"{method} ({calls}/{BUDGET}, {status}, checks {len(losses)}/{len(subset)})"
        )
        lines.append(
            f"| {label} | {metric(median(scores) if scores else None)} | {metric(median(losses) if losses else None)} | {improved}/{len(subset)} | "
            f"{post} | {ready} | {counts} | {median(times):.3f} [{min(times):.3f}, {max(times):.3f}] |"
        )
    if reasons:
        lines.extend(
            ["", "Analysis stopped. Available observations are descriptive only."]
        )
        return reasons, []
    lines.extend(
        [
            "",
            "| Candidate | Transfer W/T/L vs TPE | Median paired gain | Pilot SD used | Eligible N |"
            if historical
            else "| Candidate | Transfer W/T/L vs TPE | Median paired gain | Ties | Eligible N |",
            "|---|---:|---:|---:|---|",
        ]
    )
    simulations = []
    for method in CANDIDATES:
        gains = []
        for r in runs:
            if r["method"] != method:
                continue
            base, candidate = checks["TPE", r["seed"]], checks[method, r["seed"]]
            if not historical and task.name == "digits":
                gains.append((base["total"] - candidate["total"]) / base["n"])
            else:
                gains.append(base["loss"] - candidate["loss"])
        wins, losses = sum(x > 0 for x in gains), sum(x < 0 for x in gains)
        samples = list(
            (scenarios if historical else practical_scenarios)(task, method, gains)
        )
        simulations.extend(samples)
        sizes = (
            ", ".join(
                map(str, sorted((eligible if historical else practical_sizes)(samples)))
            )
            or "none"
        )
        diagnostic = (
            metric(samples[0]["sd"]) if historical else f"{samples[0]['ties']:.1%}"
        )
        lines.append(
            f"| {method} | {wins}/{gains.count(0)}/{losses} | {metric(median(gains))} | "
            f"{diagnostic} | {sizes} |"
        )
    return reasons, simulations


def generate(root, out, *, reassess=False):
    if out.resolve() == Path(__file__).with_name("data").resolve():
        raise ValueError("Choose a new output directory outside the v1 archive")
    panels = {task.name: read(task, root) for task in TASKS}
    versions = {p["version"] for p in panels.values()}
    if len(versions) != 1:
        raise ValueError("Mixed pilot versions")
    version = versions.pop()
    historical = version == ARCHIVE and not reassess
    lines = [
        f"# Development pilot · {version}" + ("" if historical else " · v2 analysis"),
        "",
        "Six paired starts per task. The transfer column uses a separate slice of development "
        "data. Final test data remain reserved. Losses are medians across starts, except for "
        "the two single controls. Counts sum across runs within a method. "
        "Improvement means a strict CV gain after call ten. Post-start calls include "
        "repeats. Repeats count exact physical configurations "
        "within each run. Positive paired gain favors the candidate.",
    ]
    samples = []
    if not historical:
        lines.append(
            "Feedback ready counts calls made after the method's startup requirement. "
            "Only the synthetic rank probe checks dependence on scores. "
            "Unique and repeated counts include initialization, summed within runs."
        )
    stops = []
    common = set(SIZES)
    for task in TASKS:
        reasons, rows = describe(task, panels[task.name], lines, historical=historical)
        samples.extend(rows)
        stops.extend(f"{task.name} — {r}" for r in reasons)
        for method in CANDIDATES:
            if not rows:
                common.clear()
            else:
                common &= (eligible if historical else practical_sizes)(
                    [r for r in rows if r["method"] == method]
                )
    if historical:
        historical_table(samples, lines)
    else:
        practical_table(samples, lines)
    return finish(panels, common, stops, samples, lines, out, historical)


def practical_table(samples, lines):
    lines.extend(
        [
            "",
            "## Probability of confirming a practical median gain",
            "",
            "Assume 75% wins among non-ties. In the optimistic scenario every win is "
            "worth twice the threshold. Joint success requires sign rejection and "
            "a median lower bound strictly above the threshold. The minimum joint "
            "probability is 80% with pilot ties and with no ties. Both negative "
            "controls require at least 95% withholding. Other recommendation "
            "conditions can only reduce the chance of success.",
            "",
            "| Task | Candidate | N | Scenario | Ties | Sign rejection | Joint success | Withhold |",
            "|---|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for r in samples:
        lines.append(
            f"| {r['task']} | {r['method']} | {r['n']} | {r['case']} | "
            f"{r['ties']:.1%} | {r['sign']:.2%} | {r['useful']:.5g} | {r['withhold']:.5g} |"
        )


def historical_table(samples, lines):
    lines.extend(
        [
            "",
            "## Sensitivity of the design",
            "",
            "Exact power uses the pilot tie fraction and assumes 75% wins among non-ties. "
            "Simulated rejection and precision use twice the useful reduction without "
            "additional ties. Each of these three probabilities must reach 80%. "
            "The null column checks rejection with zero simulated effect. "
            "These scenarios describe the design and do not test the pilot winners.",
            "",
            "| Task | Candidate | N | Exact power | Simulated rejection | Precision | Null rejection |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in samples:
        if r["extra"] or r["effect"] != 2:
            continue
        null = next(
            t
            for t in samples
            if all(t[k] == r[k] for k in ("task", "method", "n"))
            and t["effect"] == 0
            and t["extra"] == 0
        )
        lines.append(
            f"| {r['task']} | {r['method']} | {r['n']} | {r['exact']:.2%} | "
            f"{r['reject']:.2%} | {r['precise']:.2%} | {null['reject']:.2%} |"
        )


def finish(panels, common, stops, samples, lines, out, historical):
    lines.extend(
        [
            "",
            "## Feasibility",
            "",
            "Search calls exclude controls. Fold fits include both controls. "
            "Refits include all choices and controls. Estimates include 25% reserve. "
            "The live deadline is a separate per-search budget.",
            "",
            "| Task | N | Calls | Fold fits | Refits | Factor | Deadline s | Minutes / cap |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for task in TASKS:
        for n in SIZES:
            p = estimate(panels[task.name], n)
            lines.append(
                f"| {task.name} | {n} | {p['calls']} | {p['folds']} | {p['refits']} | "
                f"{p['factor']:.2f} | {p['deadline']:.3f} | {p['seconds'] / 60:.1f} / {MAIN_LIMIT[task.name] // 60} |"
            )
            if p["seconds"] > MAIN_LIMIT[task.name]:
                common.discard(n)
    if not common and not stops:
        stops.append(
            "No common sample size met the sensitivity, precision and time limits"
            if historical
            else "No common size passed the practical median and time requirements"
        )
    if stops:
        verdict = "**Stop before the main study.** " + ". ".join(stops) + "."
    else:
        verdict = f"**Feasible at {min(common)} fresh starts per task, pending a separate decision.**"
    lines[2:2] = [verdict, ""]
    lines.extend(
        [
            "",
            (
                "[Protocol](../README.md) · [Reproduction](../PILOT.md) · [Sensitivity scenarios](sensitivity.csv) · "
                "[Measurement environment](environment.json)"
            )
            if historical
            else "[Joint scenarios](sensitivity.csv)",
            "",
        ]
    )
    out.mkdir(exist_ok=True, parents=True)
    (out / "results.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    with (out / "sensitivity.csv").open("w", encoding="utf-8", newline="") as file:
        if samples:
            writer = csv.DictWriter(file, fieldnames=samples[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(samples)
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--reassess",
        action="store_true",
        help="Apply v2 analysis to archived pilot observations",
    )
    args = parser.parse_args()
    print(generate(args.root, args.out, reassess=args.reassess))
