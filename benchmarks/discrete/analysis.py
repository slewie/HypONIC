"""Paired comparisons on frozen search paths, conditional on measured tables."""

import json
from collections import Counter
from itertools import combinations, groupby, product
from math import comb
from statistics import mean, median

import numpy as np

from . import clocks, operators, report, search
from . import development as dev
from .transfer import PLAN, ROOT, TASKS, observation


def pairs(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("Expected matched, nonempty seed sets")
    diff = np.array([int(left[s]) - int(right[s]) for s in sorted(left)])
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    means = rng.choice(diff, (PLAN["resamples"], len(diff))).mean(axis=1) * 100
    lo, hi = np.quantile(means, [0.025, 0.975])
    return dict(
        delta=100 * diff.mean(),
        lo=lo,
        hi=hi,
        wins=sum(diff == 1),
        ties=sum(diff == 0),
        losses=sum(diff == -1),
    )


def recommend(contrasts):
    return len(contrasts) == len(PLAN["models"]) and all(
        c["delta"] >= PLAN["threshold_pp"] and c["lo"] > 0 for c in contrasts
    )


def format_pair(c):
    return f"{c['delta']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}] | {c['wins']}/{c['ties']}/{c['losses']}"


def shown(seq, func=mean):
    return f"{func(seq):.2f}" if seq else "—"


def table(rows, task, cap):
    records = {r["id"]: observation(r, task, cap) for r in rows}
    return [records[p] for p in range(24)]


def score(paths, n, train, test):
    if len({r["seed"] for r in paths}) != len(paths):
        raise ValueError("Expected one search per seed")
    ref = min((v for v, x, _ in test if v is not None and x <= 0), default=None)
    gaps, first, fees, counts, cpu = [], [], [], Counter(), []
    hits = {}
    for path in paths:
        p = path["picks"][PLAN["budgets"].index(n)]
        counts[p] += 1
        hits[path["seed"]] = dev.hit(p, test)
        if p is not None and test[p][0] is not None and test[p][1] <= 0:
            gaps.append(100 * (test[p][0] - ref) / ref)
        for i, j in enumerate(path["ids"][:n]):
            if train[j][0] is not None and train[j][1] <= 0:
                width = path["width"]
                first.append(dev.elapsed(path, train, (i // width + 1) * width))
                break
        fees.append(dev.elapsed(path, train, n))
        cpu.append(path["cpu_us"][n - 1] / 1000)
    mode, freq = counts.most_common(1)[0]
    return dict(
        hits=hits,
        reference=ref,
        gaps=gaps,
        first=first,
        fees=fees,
        cpu=cpu,
        distinct=len(set(counts) - {None}),
        mode=mode,
        frequency=freq,
    )


def compare(data, task, n, unique):
    train, test = [table(data[f"pass{k}"], task, data["cap"]) for k in (0, 1)]
    return {
        m: score(
            [
                r
                for r in data["paths"]
                if (r["task"], r["method"], r["unique"]) == (task, m, unique)
            ],
            n,
            train,
            test,
        )
        for m in PLAN["methods"]
    }


def comparisons(data, name):
    lines = [
        "",
        f"## {name.title()}",
        "",
        "| Profile | Mode | Calls | Method | Hit / 50 | Feasible / 50 | Gap mean / median % | First feasible s (count) | Total s | Proposal ms | IDs | Modal ID (count) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    contrast = []
    for task, unique, n in product(TASKS, (True, False), PLAN["budgets"]):
        mode = "unique" if unique else "raw"
        results = compare(data, task, n, unique)
        for m, r in results.items():
            hits = (
                sum(r["hits"].values())
                if r["reference"] is not None
                else "no reference"
            )
            gaps = r["gaps"]
            lines.append(
                f"| {task} | {mode} | {n} | {m} | {hits} | {len(gaps)} | {shown(gaps)} / {shown(gaps, median)} | "
                f"{shown(r['first'])} ({len(r['first'])}) | {shown(r['fees'])} | {shown(r['cpu'])} | {r['distinct']} | "
                f"{report.show_id(r['mode'])} ({r['frequency']}) |"
            )
        for m in ("tpe", "tpe1", "random"):
            delta = pairs(results["local"]["hits"], results[m]["hits"])
            effect = (
                format_pair(delta)
                if results[m]["reference"] is not None
                else "no reference | —"
            )
            contrast.append(f"| {task} | {mode} | {n} | {m} | {effect} |")
    lines += [
        "",
        "### Paired local minus comparator",
        "",
        "| Profile | Mode | Calls | Comparator | Difference pp [95% interval] | W/T/L |",
        "|---|---|---:|---|---:|---:|",
        *contrast,
    ]
    return lines


def timed_routing(timings):
    source = json.loads((ROOT / "validation.json").read_bytes())
    limits = dev.Limits(**source["limits"])
    scores = [dev.Score(**s) for s in source["scores"]]
    seconds = source["attempt_s"]
    if len(seconds) != 688 or not all(v > 0 for v in seconds):
        raise ValueError("Invalid reference timing")
    table = [(None, None, v) for v in seconds]
    _, _, budgets, _, _, paths = next(dev.replay(ROOT / "paths.jsonl"))
    paths = [clocks.apply(timings, "development", r) for r in paths]
    lines = [
        "",
        "## Matched time on validation",
        "",
        "Exploratory RouterBench quality-floor comparison. Each call is priced by the corresponding "
        "policy's elapsed increment in the exhaustive validation sweep, plus recorded search overhead. "
        "Common wall budgets of 10, 50 and 200 ms apply to all seeds, modes and methods. "
        "Each trajectory is capped at 200 calls. Incomplete batches cannot select a winner. "
        "A zero-call prefix counts as unsuccessful. Differences of microseconds are machine-dependent.",
        "",
        "| Time ms | Mode | Method | Mean completed | Feasible / 10 | Mean feasible cost (nanodollars) |",
        "|---:|---|---|---:|---:|---:|",
    ]
    for n, u in product((10, 50, 200), (False, True)):
        runs = [r for r in paths if r["unique"] == u]
        for m in search.METHODS:
            counts = []
            costs = []
            for row in runs:
                if row["method"] != m:
                    continue
                count = dev.prefix(row, table, n / 1000)
                counts.append(count)
                values = [
                    scores[p].cost
                    for p in row["ids"][:count]
                    if limits.feasible(scores[p], "quality")
                ]
                if values:
                    costs.append(min(values))
            mode = "unique" if u else "raw"
            lines.append(
                f"| {n} | {mode} | {m} | {mean(counts):.1f} | {len(costs)} | {shown(costs)} |"
            )
    return lines


def ablations():
    lines = [
        "",
        "## Development controls",
        "",
        "Exploratory changes on the original M6 training and scoring passes. Each cell gives the change "
        "in hits out of ten common seeds, in short / long / capped order. All rows except duplicate control "
        "use the unique setting. Fixed uses a 30,000 ms penalty. Balanced supplies an external start. "
        "Uniform filling is the random control. Differences across these dependent rows do not add.",
        "",
        "| Change | Comparison | 10 calls | 20 calls |",
        "|---|---|---:|---:|",
    ]
    counts = {}
    for task, k, _, _, test, rows in dev.replay(ROOT / "paths.jsonl"):
        if k or test is None:
            continue
        for r in rows:
            for n in (10, 20):
                key = (task, n, r["method"], r["unique"])
                counts[key] = counts.get(key, 0) + int(dev.hit(search.best(r, n), test))
    for label, a, b in (
        ("Start", "balanced", "local"),
        ("Duplicate control", "tpe", "tpe"),
        ("Duplicate control", "ga", "ga"),
        ("Duplicate control", "discrete_ga", "discrete_ga"),
        ("Excess feedback", "local", "fixed"),
        ("Selection", "rank_ga", "ga"),
        ("Crossover", "discrete_ga", "no_cross"),
        ("Mutation", "discrete_ga", "no_mutation"),
        ("Local slots", "memetic", "discrete_ga"),
        ("Genetic slots", "memetic", "local"),
        ("Neighbors", "local", "uniform"),
    ):
        values = []
        for n in (10, 20):
            values.append(
                " / ".join(
                    f"{counts[t, n, a, True] - counts[t, n, b, a != b]:+d}"
                    if (t, n, b, a != b) in counts
                    else "—"
                    for t in dev.REPLAY
                )
            )
        right = b + " raw" if a == b else b
        lines.append(f"| {label} | {a} minus {right} | {values[0]} | {values[1]} |")
    return lines


def uniform_success(train, test, n):
    """Probability that the best observed training ID passes the holdout check."""
    size = len(train)
    if not 1 <= n <= size or len(test) != size:
        raise ValueError("Invalid panel or call count")
    if not any(v is not None and x <= 0 for v, x, _ in test):
        return None
    ranked = sorted(
        (v, i) for i, (v, x, _) in enumerate(train) if v is not None and x <= 0
    )
    remaining = size
    total = 0
    for _, group in groupby(ranked, key=lambda pair: pair[0]):
        ids = [i for v, i in group]
        # At least one of these tied IDs and no better one. The earliest
        # sampled member of the tie is uniform by exchangeability.
        count = comb(remaining, n) - comb(remaining - len(ids), n)
        total += count * sum(dev.hit(i, test) for i in ids) / len(ids)
        remaining -= len(ids)
    return total / comb(size, n)


def transfer_replacements(models):
    lines = [
        "",
        "### Duplicate replacements in transfer",
        "",
        "Capped long workload, 20 unique calls and 50 starts. After the five common "
        "initial points there are 750 slots per method. Counts show how many slots "
        "were filled by uniform replacement of an unsent duplicate. TPE uses integer "
        "axes and receives feedback on the replacement. Local proposes unseen neighbors directly.",
        "",
        "| Model | Local | TPE-5 | TPE-1 | Random |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, d in models.items():
        counts = Counter()
        for row in d["paths"]:
            if row["task"] == "limited" and row["unique"]:
                counts[row["method"]] += len(row["repairs"])
        lines.append(
            f"| {name} | "
            + " | ".join(str(counts[k]) for k in ("local", "tpe", "tpe1", "random"))
            + " |"
        )
    return lines


def diagnostics(models):
    lines = [
        "",
        "## Exploratory sensitivity checks",
        "",
        "If all 50 paired outcomes agree, the bootstrap interval collapses. Under independent starts on fixed tables, "
        f"the exact one-sided 95% upper bound on the probability of disagreement is 1 − 0.05^(1/50) = {100 * (1 - 0.05 ** (1 / 50)):.2f}%. "
        "This also bounds the absolute difference in success probabilities. Agreement in this sample does not establish equivalence.",
        "",
        "### Uniform sampling without replacement",
        "",
        "Exact capped success probability when choosing the best feasible first-pass observation from a uniform subset. "
        "For training rank i (zero based), C(23 − i, n − 1) subsets select that ID in the absence of ties. "
        "Only selections that succeed on pass two contribute. Training ties use the first sampled member.",
        "",
        "| Model | 10 calls | 20 calls |",
        "|---|---:|---:|",
    ]
    for name, d in models.items():
        a, b = [table(d[f"pass{k}"], "limited", d["cap"]) for k in range(2)]
        values = [uniform_success(a, b, n) for n in PLAN["budgets"]]
        cells = ["—" if p is None else f"{100 * p:.2f}%" for p in values]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "### Sensitivity to one shared observation",
        "",
        "For decode only, replace the second-pass timing of ID 23 with the median of the four effective default controls. "
        "Recompute the reference minimum and rescore the same unique selections. Counts show recorded → substituted hits out of 50. "
        "The primary analysis retains the original observations.",
        "",
        "| Model | Calls | ID 23 ms | Control median ms | Local | TPE-5 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, d in models.items():
        original = table(d["pass1"], "decode", d["cap"])
        baseline = median(t["ms"][1] for t in d["pass1"] if t["id"] == -1)
        alternate = original.copy()
        alternate[23] = (baseline, *original[23][1:])
        for j, n in enumerate(PLAN["budgets"]):
            cells = []
            for m in ("local", "tpe"):
                picks = [
                    r["picks"][j]
                    for r in d["paths"]
                    if r["unique"] and r["task"] == "decode" and r["method"] == m
                ]
                cells.append(
                    " → ".join(
                        str(sum(dev.hit(p, t) for p in picks))
                        for t in (original, alternate)
                    )
                )
            lines.append(
                f"| {name} | {n} | {original[23][0]:.2f} | {baseline:.2f} | "
                + " | ".join(cells)
                + " |"
            )
    lines += [
        "",
        "### Within-block latency differences",
        "",
        "Fresh capped finalists, in protocol block order. Each difference is the long time of A minus B in milliseconds. "
        "Negative favors A. A dash means either point exceeded the cap. The three blocks share the same device.",
        "",
        "| Model | A | B | " + " | ".join(map(str, PLAN["fresh_blocks"])) + " |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, d in models.items():
        rows = {(r["block"], r["id"]): r for r in d["fresh"] if r["id"] >= 0}
        for a, b in combinations(sorted({p for k, p in rows}), 2):
            cells = []
            for k in PLAN["fresh_blocks"]:
                x, y = rows[k, a], rows[k, b]
                cells.append(
                    "—"
                    if max(x["vram"], y["vram"]) > d["cap"]
                    else f"{x['ms'][0] - y['ms'][0]:+.2f}"
                )
            lines.append(f"| {name} | {a} | {b} | " + " | ".join(cells) + " |")
    return lines


def defaults(models):
    lines = [
        "",
        "## Default settings and repeated choices",
        "",
        "Long and decode results at 20 unique calls, without a cap. Default is the median of four "
        "second-pass controls. The modal choice is the most frequent ID for local search. "
        "A negative saving means default was faster. A single ID can account for many misses or hits.",
        "",
        "| Model | Profile | Default ms | Local modal ID | Starts | First ms | Checked ms | Saving ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, data in models.items():
        for j, task in enumerate(("long", "decode")):
            r = compare(data, task, 20, True)["local"]
            baseline = median(t["ms"][j] for t in data["pass1"] if t["id"] == -1)
            p = r["mode"]
            if p is None:
                continue
            first, second = [
                table(data[f"pass{k}"], task, data["cap"])[p][0] for k in (0, 1)
            ]
            lines.append(
                f"| {name} | {task} | {baseline:.2f} | {p} | {r['frequency']} | {first:.2f} | {second:.2f} | {baseline - second:+.2f} |"
            )
    return lines


def confirmation(models):
    lines = [
        "",
        "## From replay to live search",
        "",
        "Exploratory seed 1000, capped long workload, 20 unique calls. The table and live runs share a start, "
        "but live runs collect their own measurements. Each fresh ID is timed in three shuffled blocks. "
        "The standalone cost includes the full three checks even for shared IDs. A dash indicates missing timing or no selection.",
        "",
        "| Model | Method | Table ID | Live ID | Fresh long ms [range] | Cap passes | Search + checks s |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, data in models.items():
        picked = {
            r["method"]: r["picks"][-1]
            for r in data["paths"]
            if r["seed"] == PLAN["live_seed"] and r["task"] == "limited" and r["unique"]
        }
        for run in data["live"]:
            m = run["method"]
            p = run["picks"][-1]
            checks = [r for r in data["fresh"] if r["id"] == p]
            times = report.span([r["ms"][0] for r in checks]) if checks else "—"
            passes = sum(t["vram"] <= data["cap"] for t in checks)
            total = (
                "—"
                if run["wall_s"] is None
                else f"{run['wall_s'] + sum(t['cost_s'] for t in checks):.2f}"
            )
            lines.append(
                f"| {name} | {m} | {report.show_id(picked[m])} | {report.show_id(p)} | {times} | {passes}/{len(checks)} | {total} |"
            )
    return lines


def render(models):
    if set(models) != set(PLAN["models"]):
        raise ValueError("Missing model")
    timings = clocks.read()
    models = {
        name: dict(d, paths=[clocks.apply(timings, name, r) for r in d["paths"]])
        for name, d in models.items()
    }
    effects = []
    lines = [
        "# Does local search improve capped prompt latency?",
        "",
        "## Primary comparison",
        "",
        "Success means an eligible selection within 5% of the best eligible second-pass time. "
        "Both methods get 20 unique calls and the same five starting IDs. Each row uses 50 paired starts. "
        "Positive differences favor local. A tie includes joint misses and joint successes.",
        "",
        "| Model | Local | TPE-5 | Difference pp [95% interval] | Wins/ties/losses |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, data in models.items():
        results = compare(data, "limited", 20, True)
        a, b = [results[m]["hits"] for m in ("local", "tpe")]
        if results["local"]["reference"] is None:
            lines.append(f"| {name} | — | — | No eligible reference | — |")
            continue
        c = pairs(a, b)
        effects.append(c)
        lines.append(
            f"| {name} | {sum(a.values())}/50 | {sum(b.values())}/50 | {format_pair(c)} |"
        )
    decision = (
        "Local meets the rule for inclusion in the GPU comparison."
        if recommend(effects)
        else "Retain the original GPU comparison baselines. Local did not meet the two-model rule."
    )
    lines += [
        "",
        f"**{decision}** The [fixed criterion](protocol.json) requires at least +5 percentage "
        "points and a positive lower bound separately on both models. No result is pooled across models.",
        "",
        "![Success rates on the capped long profile](success.svg)",
        "",
        "## What varies",
        "",
        "The 95% percentile intervals resample paired seed outcomes 20,000 times with seed 6508. "
        "They describe search variability conditional on the two fixed panels. A zero-width interval "
        "means the observed paired differences were constant. Repeated selections of one ID reuse one time. "
        "Profiles share processes and the 10-call prefix belongs to the same 20-call path. "
        "See [fresh blocks and default ranges](transfer.md) for hardware variability. "
        "All other comparisons are exploratory, without multiplicity adjustment.",
        "",
        "## Reading the tables",
        "",
        "Long is PG1536+24. Decode is PG128+96. Limited applies the device cap to long. "
        "TPE means batches of five, tpe1 gives immediate feedback. Random samples without replacement "
        "in both modes. Raw charges repeated calls. Unsuccessful starts stay in the hit denominator. "
        "Gap means and medians condition on a feasible checked pick. First feasible time includes "
        "the whole first successful training batch and averages only starts that found one. Total seconds "
        "sum first-pass process costs for each call and median coordinator elapsed time from three shuffled replays. Proposal ms "
        "include feedback handling through this batch. The next batch is charged on request. Confirmation is separate. IDs count distinct selected configurations.",
    ]
    lines += (
        diagnostics(models)
        + transfer_replacements(models)
        + defaults(models)
        + confirmation(models)
    )
    for name, data in models.items():
        lines += comparisons(data, name)
    return (
        "\n".join(lines + ablations() + operators.render() + timed_routing(timings))
        + "\n"
    )


def chart(models):
    labels = {"local": "Local", "tpe": "TPE-5", "tpe1": "TPE-1", "random": "Random"}
    names = {"smol": "SmolLM2 360M", "qwen": "Qwen2.5 1.5B"}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="412" viewBox="0 0 920 412" role="img" aria-labelledby="title description">',
        '<title id="title">Capped prompt latency across 50 paired starts per model</title>',
        '<desc id="description">Percentage of selected configurations within five percent of the best feasible second-pass latency, at ten and twenty unique calls.</desc>',
        '<rect width="920" height="412" fill="#ffffff"/>',
        '<g font-family="system-ui,sans-serif" fill="#172f47">',
        '<text x="34" y="39" font-size="24" font-weight="bold">Success at a fixed device memory cap</text>',
        '<text x="34" y="67" font-size="15">Share of 50 starts within 5% of the fastest feasible second-pass time</text>',
    ]
    for i, (name, data) in enumerate(models.items()):
        x = 34 + i * 450
        svg.append(
            f'<text x="{x}" y="114" font-size="18" font-weight="bold">{names[name]} · {data["cap"]} MiB</text>'
        )
        for j, n in enumerate((10, 20)):
            origin = x + 100 + j * 155
            color = ("#44699b", "#00766c")[j]
            svg.append(
                f'<text x="{origin}" y="149" font-size="14" font-weight="bold" fill="{color}">{n} calls</text>'
            )
            for k, (m, result) in enumerate(compare(data, "limited", n, True).items()):
                y = 172 + 45 * k
                if j == 0:
                    svg.append(
                        f'<text x="{x}" y="{y + 14}" font-size="15">{labels[m]}</text>'
                    )
                hits = 100 * sum(result["hits"].values()) / len(result["hits"])
                label = f"{hits:.0f}%" if result["reference"] is not None else "n/a"
                svg.extend(
                    [
                        f'<rect x="{origin}" y="{y}" width="100" height="18" rx="3" fill="#eaf0f6"/>',
                        f'<rect x="{origin}" y="{y}" width="{hits}" height="18" rx="3" fill="{color}"/>',
                        f'<text x="{origin + 106}" y="{y + 14}" font-size="13">{label}</text>',
                    ]
                )
    svg.extend(
        [
            '<path d="M34 353H884" stroke="#bfd0d9"/>',
            '<text x="34" y="383" font-size="14">Each model uses one training pass and one scoring pass. Starts share the same GPU observations.</text>',
            "</g></svg>",
        ]
    )
    return "\n".join(svg) + "\n"


def main():
    models = {name: report.load(name) for name in PLAN["models"]}
    (ROOT / "analysis.md").write_text(render(models), encoding="utf-8", newline="\n")
    (ROOT / "success.svg").write_text(chart(models), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
