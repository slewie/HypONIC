"""Report only frozen policies. Recompute every test statistic from saved choices."""

import csv
import json
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from .compare import load_frozen, oracle
from .data import ROOT, read_outcomes, read_table
from .protocol import BUDGETS, TARGETS, TASKS, UNITS, Score
from .replay import saved
from .resampling import paired_intervals, seed_intervals

NAMES = {
    "cheap": "GPT-3.5",
    "strong": "GPT-4",
    "length": "Length",
    "mix": "Coin",
    "grid": "Grid",
    "random": "Random",
    "iwpso": "IWPSO",
}


def name(row):
    if row["method"] == "tpe":
        return f"TPE-{row['batch']}"
    return NAMES[row["method"]]


def columns(masks, outcomes):
    # Broadcast the two potential outcomes only after every action is fixed.
    return tuple(
        np.where(masks, values[:, 1], values[:, 0])
        for values in (outcomes.correct, outcomes.costs)
    )


def aggregate(rows, masks, outcomes, groups):
    hits, prices = columns(masks, outcomes)
    limits = outcomes.limits()
    by_method = defaultdict(list)
    for i, r in enumerate(rows):
        by_method[r["target"], name(r), r["budget"]].append(i)
    scores = [Score(int(h), int(c)) for h, c in zip(hits.sum(1), prices.sum(1))]
    diffs = []
    for indices in by_method.values():
        diffs.extend(
            [
                100 * (hits[indices].mean(0) - outcomes.correct[:, 1]),
                1000 * (prices[indices].mean(0) - outcomes.costs[:, 1]) / UNITS,
            ]
        )
    intervals = paired_intervals(groups, np.column_stack(diffs))
    summary = {}
    for j, (key, indices) in enumerate(by_method.items()):
        selected = [rows[i] for i in indices]
        q = 100 * hits[indices].mean(1)
        cost = 1000 * prices[indices].mean(1) / UNITS
        summary[key] = dict(
            indices=indices,
            passed=sum(limits.feasible(scores[i], key[0]) for i in indices),
            accuracy=q.mean(),
            bill=cost.mean(),
            accuracy_range=(q.min(), q.max()),
            cost_range=(cost.min(), cost.max()),
            quality_ci=intervals[2 * j],
            price_ci=intervals[2 * j + 1],
            val_pass=sum(r["feasible"] for r in selected),
        )
    return summary, hits, prices, scores


def per_run(directory, frozen, scores, limits, times, masks):
    with (directory / "runs.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            "method,batch,seed,budget,target,search_s,route_us,hits,nanodollars,feasible,strong_calls".split(
                ","
            )
        )
        for r, s, t, a in zip(frozen["rows"], scores, times, masks, strict=True):
            writer.writerow(
                [
                    r["method"],
                    r["batch"],
                    r["seed"],
                    r["budget"],
                    r["target"],
                    round(r["seconds"], 6),
                    round(t, 4),
                    s.hits,
                    s.cost,
                    int(limits.feasible(s, r["target"])),
                    a.sum(),
                ]
            )


def span(pair, digits=2):
    return f"{pair[0]:.{digits}f} to {pair[1]:.{digits}f}"


def tables(directory, frozen, masks, times, inputs, outcomes, summary, hits, prices):
    rows = frozen["rows"]
    n = len(inputs)
    limits = outcomes.limits()
    floor = 100 * limits.floor / n
    cap = limits.cap * 1000 / (UNITS * n)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    counts = manifest["selected"]
    group_count = len({r[2] for r in inputs})
    train_n = manifest["splits"]["train"]["rows"]
    val_n = manifest["splits"]["validation"]["rows"]
    lines = [
        "# RouterBench held-out replay",
        "",
        f"Retained {counts['kept']:,} of {counts['rows']:,} selected questions "
        f"({counts['incomplete']} incomplete, {counts['duplicate_ids']} duplicate IDs). "
        f"Train {train_n:,}, validation {val_n:,}, test {n:,} questions in {group_count:,} groups.",
        "",
        "All prices are historical estimates in dollars per 1,000 questions. "
        "Accuracy is a percentage. Means include every seed, including misses. "
        "Pass counts test each frozen choice separately. A mean within a limit "
        "does not imply that every seed passed.",
        "",
        "![Cost and accuracy by policy, and quality passes by search budget](routing.svg)",
        "",
    ]
    for target in TARGETS:
        primary = target == "quality"
        title = (
            f"Minimum cost at {limits.floor:,} or more hits ({floor:.2f}%)"
            if primary
            else f"Maximum accuracy at up to ${cap:.4f} per 1,000 questions"
        )
        lines.extend(
            [
                f"## {title}",
                "",
                "Intervals are paired 95% group bootstrap intervals for differences "
                "from GPT-4 in percentage points and dollars per 1,000. They condition "
                "on the fitted routers. The question groups, shared by all seeds, "
                "are the sampling units.",
                "",
                "| Policy | Calls | Validation pass | Test pass | Accuracy | Cost | Δ accuracy CI | Δ cost CI |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for (t, method, budget), s in summary.items():
            if t != target:
                continue
            k = len(s["indices"])
            lines.append(
                f"| {method} | {budget} | {s['val_pass']}/{k} | {s['passed']}/{k} | "
                f"{s['accuracy']:.2f} | {s['bill']:.4f} | {span(s['quality_ci'])} | {span(s['price_ci'], 4)} |"
            )
        lines.append("")
        eligible = [
            (key, s)
            for key, s in summary.items()
            if key[0] == target
            and (
                s["accuracy"] >= floor - 1e-10 if primary else s["bill"] <= cap + 1e-12
            )
        ]
        if not eligible:
            lines.extend(["No mean policy result met the test constraint.", ""])
        elif primary:
            fixed = [s["bill"] for key, s in eligible if key[1] in ("GPT-4", "GPT-3.5")]
            if fixed and min(fixed) > 0:
                best = min(fixed)
                cheaper = [
                    key[1] + " (" + str(key[2]) + ")"
                    for key, s in eligible
                    if s["bill"] < best
                ]
                lines.extend(
                    [
                        f"The cheapest eligible fixed endpoint costs ${best:.4f}. "
                        f"Methods meeting the floor with lower mean bills include {', '.join(cheaper) or 'none'}.",
                        "",
                    ]
                )

    lines.extend(
        [
            "## Search cost and variation across seeds",
            "",
            f"Shared fitting took {frozen['training_seconds']:.2f} s and validation preparation "
            f"took {frozen['prepare_seconds']:.2f} s. Search time ends at the checkpoint score. "
            "It includes proposal generation and scoring, with fitted predictions shared. "
            "These CPU measurements are specific to this run. Route time includes text "
            "processing for a single policy. After warm-up, we time three full passes "
            "in the same shuffled order (seed 42), in batches of up to 256 prompts. "
            "We divide median elapsed time by the full question count. Timing is shared by thresholds "
            "of the same predictor. The replay made no paid calls.",
            "",
            "Both targets use the same proposals. Below, validation cost and test ranges "
            "are for the primary selection. Distinct counts refer to parameter settings, "
            "which can produce identical actions. TPE suffixes denote feedback batch size.",
            "",
            "| Policy | Calls | Mean distinct | Errors | Mean search s | Route µs/question | Validation cost | Test accuracy range | Test cost range |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for (t, method, budget), s in summary.items():
        if t != "quality":
            continue
        idx = s["indices"]
        selected = [rows[i] for i in idx]
        val = (
            np.mean([r["validation"]["cost"] for r in selected])
            * 1000
            / (UNITS * val_n)
        )
        distinct = np.mean([r["unique"] for r in selected])
        seconds = np.mean([r["seconds"] for r in selected])
        errors = sum(r["errors"] for r in selected)
        lines.append(
            f"| {method} | {budget} | {distinct:.1f} | {errors} | {seconds:.4f} | "
            f"{times[idx].mean():.2f} | {val:.4f} | {span(s['accuracy_range'])} | {span(s['cost_range'], 4)} |"
        )

    lines.extend(
        [
            "",
            "## Paired comparisons at the same proposal budget",
            "",
            "IWPSO minus batched TPE for the primary selection. Values are mean "
            "differences across the ten observed runs. The 95% intervals resample only question "
            "groups and hold those runs fixed. Positive accuracy and negative cost favor IWPSO. "
            "Check pass counts before comparing costs.",
            "",
            "| Calls | Accuracy difference (pp) | 95% CI | Cost difference | 95% CI |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    # Each metric keeps the two methods and all search seeds until resampling.
    metrics = []
    for budget in BUDGETS:
        left = summary["quality", "IWPSO", budget]["indices"]
        right = summary["quality", "TPE-10", budget]["indices"]
        for values, scale in ((hits, 100), (prices, 1000 / UNITS)):
            metrics.append(np.stack([values[left].T, values[right].T], axis=1) * scale)
    samples = np.stack(metrics, axis=1)
    groups = [row[2] for row in inputs]
    differences = (samples[:, :, 0] - samples[:, :, 1]).mean(axis=2)
    ci = paired_intervals(groups, differences)
    for j, budget in enumerate(BUDGETS):
        k = 2 * j
        lines.append(
            f"| {budget} | {differences[:, k].mean():+.2f} | {span(ci[k])} | "
            f"{differences[:, k + 1].mean():+.4f} | {span(ci[k + 1], 4)} |"
        )
    lines.extend(
        [
            "",
            "### Sensitivity to search seeds",
            "",
            "Post-hoc 95% percentile ranges for the same differences. We resample "
            "question groups and ten whole search runs (12,000 draws). Paired draws "
            "match run numbers across methods. Independent draws allow different "
            "run numbers since the same seed does not imply the same starting points. "
            "Both versions use the same questions on both sides. The split and fitted "
            "predictors stay fixed. These pointwise ranges describe sensitivity with "
            "only ten runs per method.",
            "",
            "| Calls | Accuracy (pp), paired | Accuracy (pp), independent | Cost, paired | Cost, independent |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    paired, independent = seed_intervals(groups, samples)
    for j, budget in enumerate(BUDGETS):
        k = 2 * j
        lines.append(
            f"| {budget} | {span(paired[k])} | {span(independent[k])} | "
            f"{span(paired[k + 1], 4)} | {span(independent[k + 1], 4)} |"
        )
    subjects = np.array([r[1] for r in inputs])
    lines.extend(
        [
            "",
            "## Breakdown at final budgets",
            "",
            "Each family cell shows accuracy / estimated cost. The final column halves "
            "GPT-4 prices with every decision unchanged. There is no retuning.",
            "",
            "| Target | Policy | "
            + " | ".join(f"{task} (n={sum(subjects == task)})" for task in TASKS)
            + " | Half-price scenario |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for (t, method, budget), s in summary.items():
        if budget in BUDGETS[:-1]:
            continue
        idx = s["indices"]
        cells = []
        for task in TASKS:
            mask = subjects == task
            cells.append(
                f"{100 * hits[idx][:, mask].mean():.2f} / {1000 * prices[idx][:, mask].mean() / UNITS:.4f}"
            )
        half = (
            1000 * np.where(masks[idx], prices[idx] * 0.5, prices[idx]).mean() / UNITS
        )
        lines.append(f"| {t} | {method} | " + " | ".join(cells) + f" | {half:.4f} |")
    ideal = outcomes.score(oracle(outcomes))
    lines.extend(
        [
            "",
            f"The diagnostic oracle achieves {100 * ideal.hits / n:.2f}% accuracy "
            f"at ${1000 * ideal.cost / (UNITS * n):.4f} per 1,000. It reads hidden outcomes "
            "and cannot serve as a deployable policy.",
            "",
            "[Protocol](README.md) · [Validation selections](selections.csv) · [Per-seed test results](runs.csv)",
        ]
    )
    return "\n".join(lines) + "\n"


def plot(path, curve, outcomes, summary):
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    reference = outcomes.costs[:, 1].mean()
    q, c = columns(curve, outcomes)
    colors = ["#3266a8", "#637986", "#af5321", "#007664"]
    with rc_context(
        {
            "svg.hashsalt": "routerbench",
            "svg.fonttype": "none",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig = Figure(figsize=(11.4, 4.6), layout="constrained")
        left, right = fig.subplots(1, 2)
        for ax in (left, right):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dee6e9", linewidth=0.7)
            ax.spines["bottom"].set_color("#adbcc1")
            ax.spines["left"].set_visible(False)
            ax.tick_params(length=0, pad=6)
        left.set_title(
            "Cost and accuracy on held-out questions", loc="left", pad=16, weight="bold"
        )
        left.plot(
            100 * outcomes.costs.mean(0) / reference,
            100 * outcomes.correct.mean(0),
            linestyle="--",
            color=colors[1],
            label="Expected random mix",
        )
        left.plot(
            100 * c.mean(1) / reference,
            100 * q.mean(1),
            ".-",
            color=colors[0],
            label="Ridge threshold sweep",
        )
        left.axvline(75, color="#9ba6ab", lw=1, ls=":")
        left.axhline(
            100 * outcomes.limits().floor / len(q[0]), color="#9ba6ab", lw=1, ls=":"
        )
        left.text(
            12,
            100 * outcomes.limits().floor / len(q[0]) + 0.35,
            "Quality floor",
            fontsize=9,
            color="#53616b",
        )
        left.text(
            73.5, 70, "75% cap", color="#53616b", rotation=90, ha="right", fontsize=9
        )
        for i, t in enumerate(TARGETS):
            s = summary[t, "Length", 202]
            left.scatter(
                100 * s["bill"] * UNITS / (1000 * reference),
                s["accuracy"],
                zorder=4,
                s=65,
                marker="D",
                edgecolors="white",
                color=colors[2],
                label="Length rules" if i == 0 else None,
            )
        left.set_xlabel("Historical cost relative to GPT-4 (%)")
        left.set_ylabel("Accuracy (%)")
        left.legend(frameon=True, framealpha=1, edgecolor="none", loc="lower right")
        right.set_title(
            "Search seeds meeting the quality floor", loc="left", pad=16, weight="bold"
        )
        for i, method in enumerate(["Random", "TPE-1", "TPE-10", "IWPSO"]):
            right.plot(
                range(len(BUDGETS)),
                [summary["quality", method, b]["passed"] for b in BUDGETS],
                color=colors[i],
                marker="os^D"[i],
                lw=2,
                markersize=7,
                label=method,
            )
        right.set_xticks(range(len(BUDGETS)), labels=BUDGETS)
        right.set_xlabel("Validation proposals")
        right.set_ylabel("Passing seeds out of 10")
        right.set_ylim(-0.4, 10.5)
        right.legend(
            frameon=True, framealpha=1, edgecolor="none", ncols=2, loc="upper right"
        )
        fig.savefig(path, metadata={"Date": None})


def report(directory=ROOT):
    frozen = load_frozen(directory)
    inputs = read_table(directory, "test", "inputs")
    masks, curve, times = saved(directory, frozen, len(inputs))
    outcomes = read_outcomes(directory, "test", inputs)
    with threadpool_limits(limits=1):
        summary, hits, prices, scores = aggregate(
            frozen["rows"], masks, outcomes, [row[2] for row in inputs]
        )
        text = tables(
            directory, frozen, masks, times, inputs, outcomes, summary, hits, prices
        )
    svg = directory / "routing.svg"
    plot(svg, curve, outcomes, summary)
    # Matplotlib leaves spaces at the end of multi-line SVG path commands.
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text(
        "".join(line.rstrip() + "\n" for line in lines), encoding="utf-8", newline="\n"
    )
    per_run(directory, frozen, scores, outcomes.limits(), times, masks)
    (directory / "results.md").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    report()
