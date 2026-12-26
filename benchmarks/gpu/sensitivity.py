"""Check sensitivity of frozen decisions to changing the verification session."""

import argparse
from itertools import product
from pathlib import Path
from statistics import median

from .analysis import fastest, references
from .protocol import METHODS, SEEDS, SLOWDOWN, SOURCES
from .provenance import load_series
from .transfer import break_even, frozen, verified_transfer


def summarize(choices, checks, times, costs, retuned=None):
    """Reuse setup costs, recompute scores, keep failed selections in denominators."""
    winners = [r["winner"] for r in choices]
    valid = [i for i in winners if i is not None and i in times and i in costs]
    threshold = fastest(times) * SLOWDOWN
    hits = sum(times[i] <= threshold for i in valid)
    blocks = []
    for seed in SEEDS:
        values = {
            r["tile"]: r["us"]
            for r in checks
            if r["seed"] == seed and r["us"] is not None
        }
        limit = fastest(values) * SLOWDOWN
        blocks.append(sum(i in values and values[i] <= limit for i in valid))

    savings = []
    for r in choices:
        i = r["winner"]
        if i not in valid:
            continue
        if retuned is None:
            # Search costs are per run even when multiple runs pick the same tile.
            setup = r["ms"] if costs[i] is None else costs[i]
            n = break_even(setup, times[None], times[i])
        else:
            target = retuned["winner"]
            if target is None or target not in times:
                continue
            n = break_even(retuned["ms"] - costs[i], times[i], times[target])
        savings.append(n)
    finite = [n for n in savings if n is not None]
    pay = f"{median(finite):,.0f}" if finite else "never"
    if len(savings) != len(choices):
        pay = "incomplete"
    return [
        len(set(i for i in winners if i is not None)),
        f"{hits}/{len(choices)}",
        f"{min(blocks)}–{max(blocks)}",
        f"{len(finite)}/{len(choices)}",
        pay,
    ]


def render(folder):
    lines = [
        "# Sensitivity to the verification session",
        "",
        "Both sessions use the same frozen choices, setup costs and input seeds.",
        "The second session is a sensitivity check, with no new optimizer runs.",
        "The IDs column counts distinct winners. Hits use each session's 5% threshold.",
        "Range gives the minimum and maximum hit counts when each input block",
        "alone defines the threshold and ranks the winners. Counts share measurements.",
        "Savings gives the fraction with a positive time saving. Calls is the median",
        "break-even among finite cases. Never means no positive saving. Incomplete",
        "indicates missing comparisons. Failed choices count as misses.",
        "",
        "Source compares the original search to torch.mm. Warm rows assume a",
        "populated cache. Transfer charges a single cold evaluation against torch.mm.",
        "Retune compares the same exhaustive holdout choice to each transferred",
        "tile and charges the extra setup. Hits in both holdout tables describe",
        "the transferred tiles. Cache labels identify the original search.",
        "",
    ]
    for scale in SOURCES:
        _, table, ids, eligible = frozen(folder, scale)
        _, costs, baseline, holdout_checks = verified_transfer(
            folder, scale, ids, eligible
        )
        for label in ("source", "transfer", "retune"):
            name = "source" if label == "source" else "transfer"
            primary = (
                load_series(folder, name, scale)["checks"]
                if name == "source"
                else holdout_checks
            )
            repeat = load_series(folder / "repeat", name, scale)
            lines.extend(
                [
                    f"## {scale.title()} · {label}",
                    "",
                    "| Cache | Method | Session | IDs | Hits | Range | Savings | Calls |",
                    "|---|---|---|---:|---:|---:|---:|---:|",
                ]
            )
            sessions = [
                (checks, references(checks, eligible)) for checks in (primary, repeat)
            ]
            for mode, method in product(("cold", "warm"), METHODS):
                choices = [table[mode, method, s] for s in SEEDS]
                for session, (checks, times) in enumerate(sessions, 1):
                    charges = dict.fromkeys(eligible) if name == "source" else costs
                    cells = summarize(
                        choices,
                        checks,
                        times,
                        charges,
                        baseline if label == "retune" else None,
                    )
                    lines.append(
                        "| "
                        + " | ".join(map(str, [mode, method, session, *cells]))
                        + " |"
                    )
            lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    (folder / "sensitivity.md").write_text(render(folder), encoding="utf-8")
