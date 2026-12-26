"""Rebuild paired savings, decision, service costs and figure from locked records."""

import argparse
from math import ceil
from pathlib import Path
from statistics import mean, median

import numpy as np

from .analysis import evaluate, read_series, require, summary, write_csv
from .ledger import PLAN


def start_count():
    count = len(PLAN["seeds"])
    return "three" if count == 3 else str(count)


def horizon():
    n = PLAN["requests"]
    return f"{n:,} request" if n == 1 else f"{n:,} requests"


def select(rows, method, rule, mode="calls"):
    return [
        r for r in rows if (r["method"], r["rule"], r["mode"]) == (method, rule, mode)
    ]


def primary(rows):
    seeds = PLAN["seeds"]
    n = PLAN["evaluation"]["blocks"]
    keys = [(b, s) for b in range(n) for s in seeds]
    arms = []
    for rule in ("ordinary", "adaptive"):
        arm = select(rows, "local", rule)
        index = {(r["block"], r["seed"]): r for r in arm}
        require(
            len(arm) == len(keys) and set(index) == set(keys),
            "Incomplete primary pairs",
        )
        arms.append([index[k] for k in keys])
    ordinary, adaptive = arms
    pairs = []
    for lhs, rhs in zip(ordinary, adaptive, strict=True):
        require(lhs["baseline"] == rhs["baseline"], "Unpaired controls")
        benefit = rhs["saving"] - lhs["saving"]
        pairs.append(
            dict(
                block=lhs["block"],
                seed=lhs["seed"],
                baseline_ns=lhs["baseline"],
                ordinary_id=lhs["winner"],
                adaptive_id=rhs["winner"],
                ordinary_saving_ns=lhs["saving"],
                adaptive_saving_ns=rhs["saving"],
                search_delta_ns=lhs["cost"] - rhs["cost"],
                benefit_ns=benefit,
                relative=benefit / (PLAN["requests"] * lhs["baseline"]),
            )
        )
    matrix = np.array([p["relative"] for p in pairs]).reshape(n, len(seeds))
    blocks = matrix.mean(axis=1)
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    draws = rng.choice(blocks, (PLAN["bootstrap_draws"], n)).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    loo = (blocks.sum() - blocks) / (n - 1)
    if min(low, loo.min()) > PLAN["practical"]:
        decision = "Investigate transfer before considering an interface."
    elif high < 0:
        decision = "Keep ordinary selection. The interval favors ordinary."
    else:
        decision = "Keep ordinary selection. The registered practical benefit was not established."
    repeats = sum(r["repeats"] > 0 for r in adaptive)
    switches = (
        "Only one branch occurred, so the value of switching remains unresolved."
        if repeats in (0, len(adaptive))
        else "Both branches occurred."
    )
    text = (
        f"**{decision}**\n\n"
        f"Adaptive local repeated the leaders in {repeats}/{len(adaptive)} paths. {switches}\n\n"
        f"Mean savings versus ordinary local were {blocks.mean():+.3%} of the baseline bill "
        f"(95% paired block bootstrap interval {low:+.3%} to {high:+.3%}). "
        f"The practical threshold was {PLAN['practical']:.0%}. Leaving out one block gives "
        f"{loo.min():+.3%} to {loo.max():+.3%}.\n\n"
        f"Across {len(pairs)} paired paths the mean difference was "
        f"{mean(p['benefit_ns'] for p in pairs) / 1e6:+.3f} ms per {horizon()}, "
        f"including {mean(p['search_delta_ns'] for p in pairs) / 1e6:+.3f} ms from search cost. "
        f"The selected ID changed in {sum(p['ordinary_id'] != p['adaptive_id'] for p in pairs)} pairs. "
        f"Adaptive cost more in {sum(p['benefit_ns'] < 0 for p in pairs)} pairs.\n\n"
        f"![Paired benefit per block](blocks.svg)\n\n"
        f"The [paired results](pairs.csv) use {n} blocks as resampling units. "
        f"Each averages {start_count()} starts sharing the same measurements. Positive values favor adaptive. "
        "Conditional means by seed were "
        + ", ".join(f"{seed} ({v:+.3%})" for seed, v in zip(seeds, matrix.mean(axis=0)))
        + ". These are checks on start sensitivity on one host.\n"
    )
    return pairs, blocks, text


def figure(blocks):
    values = blocks * 100
    step = max(0.1, ceil(max(abs(values)) * 10 / 3) / 10)
    zero = 196
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 364" role="img" aria-labelledby="title desc">',
        '<title id="title">Local search, adaptive savings versus ordinary by block</title>',
        f'<desc id="desc">Percentage of baseline cost saved, averaged over {start_count()} paired starts. Negative values favor ordinary selection.</desc>',
        '<rect width="860" height="364" rx="12" fill="#f8fafc"/>',
        '<g font-family="system-ui, sans-serif" fill="#16293f">',
        '<text x="26" y="33" font-size="20" font-weight="600">Local search · savings from adaptive selection</text>',
        f'<text x="26" y="56" font-size="14">Share of baseline cost, averaged over {start_count()} starts per block</text>',
    ]
    for j in range(-3, 4):
        y = zero - 38 * j
        color = "#8396ab" if j == 0 else "#dce4ec"
        lines.append(
            f'<path d="M75 {y}H838" stroke="{color}"/><text x="66" y="{y + 4}" text-anchor="end" font-size="12">{j * step:.1f}%</text>'
        )
    width = 760 / len(values)
    for i, v in enumerate(values):
        x = 77 + width * (i + 0.5)
        height = abs(38 * v / step)
        y = zero - height if v >= 0 else zero
        color = "#087e79" if v >= 0 else "#be4b29"
        lines.append(
            f'<rect x="{x - width * 0.34:.2f}" y="{y:.2f}" width="{width * 0.68:.2f}" height="{height:.2f}" fill="{color}"><title>Block {i}, {v:+.3f}%</title></rect>'
        )
        lines.append(
            f'<text x="{x:.2f}" y="331" font-size="12" text-anchor="middle">{i}</text>'
        )
    lines.append(
        '<text x="455" y="353" font-size="13" text-anchor="middle">Block</text></g></svg>'
    )
    return "\n".join(lines) + "\n"


def service_table(rows):
    def typical(values):
        return f"{median(values):.1f}" if values else "—"

    lines = [
        "| Method | Rule | Total (ms) | Losses | Retained / fallback | Break-even N | Hit time (ms) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for m in [*PLAN["methods"], "grid"]:
        for rule in PLAN["rules"]:
            group = select(rows, m, rule)
            if not group:
                continue
            total = mean(r["cost"] + PLAN["requests"] * r["service"] for r in group)
            payback = typical([r["payback"] for r in group if r["payback"] is not None])
            target = typical(
                [r["target"] / 1e6 for r in group if r["target"] is not None]
            )
            lines.append(
                f"| {m} | {rule} | {total / 1e6:.2f} | {sum(r['saving'] < 0 for r in group)} "
                f"| {sum(r['retained'] for r in group)} / {sum(r['fallback'] for r in group)} | {payback} | {target} |"
            )
    return "\n".join(lines) + "\n"


def build(directory, output):
    _, panels = read_series(directory, "evaluation")
    rows = list(evaluate(panels))
    pairs, blocks, headline = primary(rows)
    text = (
        "# Confirming the leaders in CPU retrieval\n\n"
        + headline
        + "\nSee the [registered protocol](README.md) and [control log](evaluation/README.md) "
        "for the calibration discrepancy, order effects and scope.\n\n"
        "## Exploratory comparisons\n\n"
        + summary(rows)
        + "\n### Full-budget service economics\n\n"
        f"Mean total cost includes tuning and {horizon()}. Losses compare with keeping the baseline. "
        "Retention includes fallback. Break-even is the median of finite per-path counts. "
        "Equal or slower service has no finite break-even. Hit time is the median among hits only. "
        "See the counts above for misses.\n\n" + service_table(rows)
    )
    output.mkdir(exist_ok=True, parents=True)
    write_csv(output / "pairs.csv", pairs)
    for name, content in [("results.md", text), ("blocks.svg", figure(blocks))]:
        (output / name).write_text(content, encoding="utf-8", newline="\n")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.directory, args.output)
