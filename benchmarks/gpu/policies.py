"""Distinguish hardware selections from a controlled replay on shared costs."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random

import optuna

from .analysis import summary
from .protocol import METHODS, SEEDS, SLOWDOWN, SOURCES, grid
from .provenance import load_series
from .tune import allowed, search


def origin(run):
    if run["winner"] is None:
        return "miss"
    if run["method"] == "autotune":
        return "grid"
    index, trial = next(
        (i, t) for i, t in enumerate(run["trials"]) if t["tile"] == run["winner"]
    )
    if trial["origin"] in ("duplicate", "forbidden"):
        return "repair"
    return "start" if index < 4 else "later"


def control(scale, seed, method, repair, observed):
    tiles = grid(scale)
    start = Random(17000 + seed).sample(allowed(scale), 4)
    path = []

    def evaluate(tile, _):
        i = tiles.index(tile)
        path.append(i)
        return observed[i]

    search(method, scale, seed, evaluate, initial=start, repair=repair, width=4)
    if path[:4] != [tiles.index(t) for t in start]:
        raise ValueError("Unmatched starts")
    return path


def render(folder):
    lines = [
        "# Selection audit",
        "",
        "Hardware trials with the original duplicate policy. Each origin column gives",
        "winners (successful winners). Repairs take precedence over position.",
        "Start means slots 1–4 and later means direct proposals after slot 4.",
        "TPE receives each observation immediately and has four startup trials.",
        "IWPSO updates after four. Random and exhaustive order ignore scores.",
        "",
        "| Grid | Cache | Method | Replacements / calls | Start | Later | Repair | Exhaustive |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    replay = [
        "",
        "## Offline control",
        "",
        f"Optuna {optuna.__version__}. For each grid, cache and seed, all methods read",
        "the same exhaustive tuning measurements, start with the same four legal",
        "tiles sampled without replacement (seed + 17000), and ask in fours.",
        "In paid mode duplicates consume slots at the same recorded score.",
        "Repair mode substitutes unseen tiles. Both modes exclude forbidden tiles.",
        "Success uses independent verification. Counts cover five search seeds.",
        "These are conditional simulations with shared noise and no new hardware",
        "or optimizer time measurements. A missing grid score precludes replay.",
        "",
        "| Grid | Cache | Duplicates | Method | Unique / paid | Successes |",
        "|---|---|---|---|---:|---:|",
    ]
    for scale in SOURCES:
        data = load_series(folder, "source", scale)
        times, table = summary(data, scale)
        limit = SLOWDOWN * min(t for i, t in times.items() if i is not None)
        for mode in ("cold", "warm"):
            for method in METHODS:
                runs = [
                    r
                    for r in data["runs"]
                    if r["mode"] == mode and r["method"] == method
                ]
                trials = [t for r in runs for t in r["trials"]]
                counts = Counter(origin(r) for r in runs)
                hits = Counter(
                    origin(r) for r in runs if table[mode, method, r["seed"]]["success"]
                )
                repairs = sum(t["origin"] in ("duplicate", "forbidden") for t in trials)
                cells = [
                    f"{counts[k]} ({hits[k]})"
                    for k in ("start", "later", "repair", "grid")
                ]
                lines.append(
                    f"| {scale} | {mode} | {method} | {repairs}/{len(trials)} | "
                    + " | ".join(cells)
                    + " |"
                )
                if method == "autotune":
                    costs = {
                        r["seed"]: {t["tile"]: t["us"] for t in r["trials"]}
                        for r in runs
                    }
            if any(None in c.values() for c in costs.values()):
                continue
            for repair, method in product((False, True), METHODS[:-1]):
                paid = unique = hits = 0
                for seed in SEEDS:
                    path = control(scale, seed, method, repair, costs[seed])
                    paid += len(path)
                    unique += len(set(path))
                    winner = min(path, key=costs[seed].get)
                    hits += times.get(winner, float("inf")) <= limit
                policy = "repair" if repair else "paid"
                replay.append(
                    f"| {scale} | {mode} | {policy} | {method} | {unique}/{paid} | {hits}/5 |"
                )
    return "\n".join(lines + replay) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    (folder / "policies.md").write_text(render(folder), encoding="utf-8")
