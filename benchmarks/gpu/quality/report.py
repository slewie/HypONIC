"""Reproduce the time-to-quality tables and empirical attainment curves offline."""

import argparse
from pathlib import Path
from statistics import mean, median

from . import protocol as p
from . import workload as w
from .analysis import (
    capped,
    comparison,
    eligible,
    leave_one_out,
    load,
    projection,
    stats,
    summary,
    timely,
)
from .evidence import DATA, profile


def stability(sessions, scores):
    lines = [
        "",
        "## What drove the deadline result?",
        "",
        "Warm runs only. Reached counts every hit within the evaluation budget.",
        "Penalty is the contribution of misses and late hits to the capped mean",
        "in ms. The range shows adjusted time saved versus NumPy after dropping",
        "each warm block in turn, including its NumPy run. The cold triplet stays.",
        "These are sensitivity checks, without confidence bounds.",
        "",
        "| Panel | Session | Method | Reached | Late | Timely | Penalty | Savings range |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for s in sessions:
        size = s["size"]
        methods = summary([s], scores)[size, s["session"]]
        reduced = list(leave_one_out(s, scores))
        for name, a in methods.items():
            gains = [comparison(size, m["numpy"], m[name])[0] for m in reduced]
            span = "—" if name == "numpy" else f"{min(gains):+.1%} to {max(gains):+.1%}"
            penalty = (a["n"] - a["hits"]) * p.HORIZON / a["n"]
            lines.append(
                f"| {size} | {s['session']} | {name} | {a['hits'] + a['late']}/{a['n']} | {a['late']} | {a['hits']} | {penalty:.2f} | {span} |"
            )
    if "pairs" in sessions[0]:
        lines += [
            "",
            "### Matched GPU replays",
            "",
            "Both GPU methods replay every native warm CUDA seed in alternating",
            "order after the main series. Their checkpoint losses must match the",
            "original path. These rows reuse the same seeds and are excluded from",
            "all primary estimates. The independent CPU generator is checked using",
            "a common random tape in the numerical pass.",
            "",
            "| Panel | Session | Method | Reached | Timely | Capped ms | Full median ms |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
        for s in sessions:
            size = s["size"]
            for key in p.BACKENDS[1:]:
                runs = [
                    r for pair in s["pairs"] for r in pair["runs"] if r["method"] == key
                ]
                reached = sum(r["trace"][-1][1] <= p.TARGET[size] for r in runs)
                hits = sum(timely(r, size) is not None for r in runs)
                cost = sum(capped(r, size) for r in runs) / len(runs)
                full = median(r["trace"][-1][2] for r in runs)
                lines.append(
                    f"| {size} | {s['session']} | {key} | {reached}/{len(runs)} | {hits} | {cost:.2f} | {full:.2f} |"
                )
        lines += [
            "",
            "Full-run comparisons use the same CUDA seed within each pair.",
            "The medians below pool the two sessions for each panel.",
            "",
            "| Panel | Compiled faster | Eager median ms | Compiled median ms |",
            "|---|---:|---:|---:|",
        ]
        for size in w.SIZES:
            pairs = [
                {r["method"]: r["trace"][-1][2] for r in pair["runs"]}
                for s in sessions
                if s["size"] == size
                for pair in s["pairs"]
            ]
            wins = sum(pair["compiled"] < pair["eager"] for pair in pairs)
            eager, compiled = [
                median(pair[k] for pair in pairs) for k in p.BACKENDS[1:]
            ]
            lines.append(
                f"| {size} | {wins}/{len(pairs)} | {eager:.2f} | {compiled:.2f} |"
            )
    return lines


def costs(sessions, scores):
    lines = [
        "",
        "### When does compilation pay for itself?",
        "",
        "For N full searches, charge N times the estimated warm duration",
        "plus positive first-use excess over that duration. Subtract the",
        "alternative's own startup when comparing costs. Compiler callbacks",
        "are already included. Compare against the faster warm alternative",
        "under each estimator. Round up to the first whole search at parity.",
        "A dash means no steady saving. This assumes one reusable set of",
        "graphs and stable runtimes. It ignores target attainment.",
        "",
        "The original projection uses medians. Means estimate cumulative",
        "cost including slower runs. Savings in seconds at 1,000 full searches",
        "favor compiled when positive. Ranges omit one warm block at a time",
        "and keep the same cold observations. Each session has just one",
        "first use per method. These scenarios carry no confidence bounds.",
        "",
        "| Panel | Session | Warm estimate | Alternative | Searches to parity | Saved at 1,000 (s) | Omit one block (s) |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    methods = summary(sessions, scores)
    for s in sessions:
        key = s["size"], s["session"]
        reduced = list(leave_one_out(s, scores))
        for estimator in (median, mean):
            other, n, net = projection(methods[key], estimator)
            estimates = [projection(m, estimator)[2] for m in reduced]
            lines.append(
                f"| {key[0]} | {key[1]} | {estimator.__name__} | {other} | {n or '—'} | {net:+.3f} | {min(estimates):+.3f} to {max(estimates):+.3f} |"
            )
    return lines


def table(sessions, holdout, scores, host):
    lines = [
        "# Time to a routing target",
        "",
        (
            "Repeat with new seeds and a tensor offset. Matched GPU replays are separate."
            if sessions[0].get("series") == p.REPEAT
            else "Original series with a fixed Python offset. No matched timing replays."
        ),
        "",
        f"{host['gpu']} and {host['processor']}. All times are in ms.",
        "ARC uses 306 validation questions (target 857). Pool includes ARC",
        "and uses 4,915 (target 28,935). Lower loss is better within a panel.",
        "Every search runs for 5,157 candidates, including the 37-point tail.",
        "",
        "![Fraction reaching the target by host delivery time](attainment.svg)",
        "",
        "Timely means the first qualifying checkpoint arrived by 50 ms. Late",
        "counts first hits after that deadline. All remaining runs missed the",
        "target entirely. Capped time is the mean over **all** runs, charging",
        "50 ms for both kinds of miss. Full is median total elapsed time.",
        "Peak is the maximum tracked allocation in MiB.",
        "",
        "| Panel | Phase | Method | Timely | Late | Capped | Full | Peak |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    quality = []
    for size in w.SIZES:
        for phase in ("first", "warm"):
            for name in p.BACKENDS:
                rows = [
                    r
                    for s in sessions
                    if s["size"] == size
                    for r in s["rows"]
                    if r["method"] == name and bool(r["block"]) == (phase == "warm")
                ]
                a = stats(rows, size, scores)
                label = f"| {size} | {phase} | {name} |"
                lines.append(
                    f"{label} {a['hits']}/{a['n']} | {a['late']} | {a['time']:.2f} | {a['full']:.2f} | {a['peak']:.2f} |"
                )
                display = "—" if a["delivered"] is None else f"{a['delivered']:.1f}"
                quality.append(
                    f"{label} {a['valid']:.1f} | {a['test']:.1f} | {display} |"
                )
    lines += [
        "",
        "## Equal-budget quality",
        "",
        "Mean total loss at the end of each run, including misses. The last",
        "column scores only timely first hits on test. It is conditional on",
        "success and unavailable when none arrived. Test counts are 314 for",
        "ARC and 4,887 for pool. The scoring rule charges 20 per error and",
        "three per escalation. No test outcome enters optimization.",
        "",
        "| Panel | Phase | Method | Validation | Test | Test at timely hit |",
        "|---|---|---|---:|---:|---:|",
        *quality,
        "",
    ]
    for panel in holdout:
        b = panel["baselines"]
        lines.append(
            f"* {panel['size']} test loss was {b['uniform']['loss']:,} for uniform weights and {b['single']['loss']:,} for the validation-selected single model."
        )
    lines += [
        "",
        "## Session sensitivity and startup",
        "",
        "Compiler sums Inductor backend calls inside first use. Full first use",
        "also includes tracing, dispatch, transfers and execution. Adjusted",
        "adds positive first-use excess over the warm median divided by 1,000",
        "to warm capped time. It can exceed 50 ms. All warm columns use six",
        "searches per session. Test is mean final test loss.",
        "",
        "| Panel | Session | Method | First | Compiler | Warm full | Timely | Capped | Adjusted | Test |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (size, session), methods in summary(sessions, scores).items():
        for name, a in methods.items():
            lines.append(
                f"| {size} | {session} | {name} | {a['cold']:.2f} | {a['compiler']:.2f} | {a['full']:.2f} | {a['hits']}/{a['n']} | {a['time']:.2f} | {a['adjusted']:.2f} | {a['test']:.1f} |"
            )
    lines += [
        *costs(sessions, scores),
        *stability(sessions, scores),
        "",
        "## Within-block differences",
        "",
        "GPU minus NumPy in ms. Positive means CPU was faster. Block zero",
        "is first use. Each pair of columns gives complete and capped time.",
        "Orders use N for NumPy, E for eager and C for compiled. Each seed",
        "has its own path. Difficulty can vary within a block.",
        "",
        "| Panel | Session | Block | Order | E full | E capped | C full | C capped |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for s in sessions:
        size = s["size"]
        for block in range(7):
            runs = {r["method"]: r for r in s["rows"] if r["block"] == block}
            order = "".join(k[0].upper() for k in runs)
            cpu = runs["numpy"]
            diff = []
            for name in p.BACKENDS[1:]:
                r = runs[name]
                diff.extend([r["ms"] - cpu["ms"], capped(r, size) - capped(cpu, size)])
            lines.append(
                f"| {size} | {s['session']} | {block} | {order} | "
                + " | ".join(f"{n:+.2f}" for n in diff)
                + " |"
            )
    return "\n".join(lines) + "\n"


def figure(sessions):
    colors = ["#174a9e", "#a34309", "#087664"]
    styles = ["", "9 4", "3 4"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 374" role="img" aria-labelledby="title desc">',
        '<title id="title">Validation targets reached within 50 ms</title>',
        '<desc id="desc">Empirical share of all warm searches by first qualifying host checkpoint. The table gives exact results.</desc>',
        '<rect width="960" height="374" fill="#ffffff"/>',
        '<g font-family="system-ui, sans-serif" font-size="13" fill="#22364a">',
        '<text x="30" y="34" font-size="21" font-weight="bold">Warm searches reaching target</text>',
    ]
    for i, name in enumerate(("NumPy", "Eager", "Compiled")):
        x = 565 + i * 116
        svg.append(
            f'<path d="M{x} 28h30" fill="none" stroke="{colors[i]}" stroke-width="3" stroke-dasharray="{styles[i] or "none"}"/>'
        )
        svg.append(f'<text x="{x + 38}" y="33">{name}</text>')
    for i, size in enumerate(w.SIZES):
        x = 68 + 457 * i
        label = "ARC-Challenge" if size == "arc" else "Pooled questions"
        svg.append(
            f'<text x="{x}" y="76" font-size="16" font-weight="bold">{label} · n = {w.SIZES[size]:,}</text>'
        )
        for pct in range(0, 101, 25):
            y = 300 - 2 * pct
            svg.append(f'<path d="M{x} {y}h390" stroke="#d7dfe7"/>')
            svg.append(f'<text x="{x - 9}" y="{y + 4}" text-anchor="end">{pct}%</text>')
        for t in range(0, p.HORIZON + 1, 10):
            svg.append(
                f'<text x="{x + 390 * t / p.HORIZON:g}" y="322" text-anchor="middle">{t}</text>'
            )
        for j, key in enumerate(p.BACKENDS):
            rows = [
                r
                for s in sessions
                if s["size"] == size
                for r in s["rows"]
                if r["block"] and r["method"] == key
            ]
            hits = sorted(t for r in rows if (t := timely(r, size)) is not None)
            steps = [f"M{x} 300"]
            for k, t in enumerate(hits, 1):
                steps.append(
                    f"H{x + 390 * t / p.HORIZON:.3f}V{300 - 200 * k / len(rows):.3f}"
                )
            steps.append(f"H{x + 390}")
            svg.append(
                f'<path d="{" ".join(steps)}" stroke="{colors[j]}" fill="none" stroke-width="3" stroke-dasharray="{styles[j] or "none"}"><title>{key} {len(hits)}/{len(rows)}</title></path>'
            )
    svg += [
        '<text x="480" y="355" text-anchor="middle">Time to host delivery (ms) · 12 searches per method and panel</text>',
        "</g>",
        "</svg>",
    ]
    return "\n".join(svg) + "\n"


def decisions(methods, diagnostics):
    lines = [
        "# Evidence for the two decisions",
        "",
        "## GPU interface",
        "",
        "Compare each warm GPU series with NumPy in the same session. Require",
        "at least 20% lower adjusted time, no fewer timely deliveries and a",
        "mean final test loss increase of at most 0.005 after division by 20",
        "times the test count. The same method must pass all four comparisons.",
        "Positive time savings favor GPU. Positive loss differences favor CPU.",
        "The decision uses unrounded values, after the [data checks](profile.md).",
        "",
        "| Panel | Session | Method | Time saved | Extra timely hits | Test loss difference | Pass |",
        "|---|---:|---|---:|---:|---:|---|",
    ]
    for (size, session), series in methods.items():
        for key in p.BACKENDS[1:]:
            gain, hits, quality, passed = comparison(size, series["numpy"], series[key])
            lines.append(
                f"| {size} | {session} | {key} | {gain:+.1%} | {hits:+d} | {quality:+.5f} | {'yes' if passed else 'no'} |"
            )
    lines += [
        "",
        "Eligible methods — " + (", ".join(eligible(methods)) or "none") + ".",
        "",
        "## Custom optimizer kernel",
        "",
        "Divide median attributed CUDA activity by median plain wall time",
        "from separate matched replays. The objective includes the application",
        "matrix product. It is outside the optimizer update. A 30% share would",
        "only identify a candidate for investigation. The same removable",
        "operation needs confirmation on both panels before prototyping.",
        "",
        "| Panel | Method | Motion | Records | Objective | All device work |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for size in w.SIZES:
        for name in p.BACKENDS[1:]:
            rows = diagnostics["results"][size + "-" + name]["passes"]
            elapsed = median(r["times"]["plain"] for r in rows)
            shares = [
                median(r["activity"]["scopes"][k] for r in rows) / elapsed
                for k in ("motion", "records", "objective")
            ]
            shares.append(median(r["activity"]["ms"] for r in rows) / elapsed)
            lines.append(
                f"| {size} | {name} | " + " | ".join(f"{r:.1%}" for r in shares) + " |"
            )
    return "\n".join(lines) + "\n"


def render(directory=DATA):
    sessions, holdout, diagnostics, scores = load(directory)
    return {
        "results.md": table(sessions, holdout, scores, diagnostics["host"]),
        "attainment.svg": figure(sessions),
        "profile.md": profile(diagnostics),
        "decision.md": decisions(summary(sessions, scores), diagnostics),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rendered = render(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in rendered.items():
        (args.out / name).write_text(value, encoding="utf-8", newline="\n")
