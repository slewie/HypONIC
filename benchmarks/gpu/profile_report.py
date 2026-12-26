"""Offline accounting for full searches and synchronized quality traces."""

import argparse
import json
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from .analysis import require, spread
from .profile import BACKENDS, CASES
from .protocol import GENERATIONS, SEEDS, TARGETS

STAGES = ("inputs", "rng", "motion", "objective", "records", "sync", "result")


def checked(rows):
    runs = {}
    for r in rows:
        key = (r["objective"], tuple(r["size"]), r["backend"], r["seed"])
        budget = r["size"][0] * (GENERATIONS + 1)
        require(
            key not in runs and r["first"] == (r["seed"] == 777), "Unexpected repeat"
        )
        require(
            r["evals"] == budget
            and 0 < r["ms"] < float("inf")
            and isfinite(r["score"]),
            "Invalid run",
        )
        runs[key] = r
        if r["first"]:
            continue
        require(
            r["peak_bytes"] > 0
            and set(r["stages_ms"]) == set(STAGES)
            and sum(r["stages_ms"].values()) > 0
            and all(isfinite(x) and x >= 0 for x in r["stages_ms"].values()),
            "Invalid profile",
        )
        require(len(r["checkpoints"]) == GENERATIONS + 1, "Missing checkpoint")
        hit = None
        last = 0
        best = float("inf")
        for i, (used, value, ms) in enumerate(r["checkpoints"], 1):
            require(
                used == i * r["size"][0]
                and last <= ms < float("inf")
                and isfinite(value)
                and value <= best,
                "Bad trajectory",
            )
            if hit is None and value <= TARGETS[key[0]]:
                hit = ms
            last = ms
            best = value
        require(
            r["hit_ms"] == hit and best == r["score"], "Wrong target time or result"
        )
    require(
        set(runs)
        == {
            (o, size, b, s)
            for (o, size), b, s in product(CASES, BACKENDS, (*SEEDS, 777))
        },
        "Incomplete profile",
    )
    # Both GPU paths consume the same native draws. Check every incumbent.
    for (objective, size), seed in product(CASES, SEEDS):
        eager, compiled = [
            runs[objective, size, backend, seed]["checkpoints"]
            for backend in ("eager", "compiled")
        ]
        require(
            all(
                isclose(a[1], b[1], rel_tol=1e-10, abs_tol=1e-10)
                for a, b in zip(eager, compiled, strict=True)
            ),
            "Compiled trajectory changed",
        )
    return runs


def render(folder):
    runs = checked(json.loads((folder / "population.json").read_text(encoding="utf-8")))
    lines = [
        "# Running IWPSO in batches",
        "",
        "First use includes specialization. Later shapes in the same process",
        "can reuse code. Full time is the uninstrumented median [min, max]",
        "over seeds 0–4. A separate replay synchronizes the incumbent after",
        "each batch, including initialization. Hit times cover successes only.",
        "They can exceed full times because of synchronization. Peaks are maxima",
        "from tracemalloc (CPU) or allocated tensor bytes (CUDA), excluding",
        "the runtime, cached memory and the fixed host dataset.",
        "",
        "| Objective | P × D | Backend | First ms | Full ms | End score | Hits | Hit ms | Peak MiB |",
        "|---|---|---|---:|---|---:|---:|---|---:|",
    ]
    detail = [
        "",
        "## Instrumented replay",
        "",
        "Median milliseconds per stage across five separate replays. The final",
        "column is the median of within-run shares of the instrumented total.",
        "CUDA events include launch gaps. Input preparation includes any host",
        "to device copy. Sync covers the initial validity check. Result includes",
        "returning the winning vector and scalars. Instrumentation particularly",
        "affects small populations. Stage times do not sum to uninstrumented wall time.",
        "",
        "| Workload | Backend | Inputs | RNG | Motion | Objective | Records | Sync | Result | Largest share |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for (o, size), b in product(CASES, BACKENDS):
        rows = [runs[o, size, b, s] for s in SEEDS]
        hits = [r["hit_ms"] for r in rows if r["hit_ms"] is not None]
        label = f"{size[0]} × {size[1]}"
        fields = [
            o,
            label,
            b,
            f"{runs[o, size, b, 777]['ms']:.2f}",
            spread([r["ms"] for r in rows]),
            f"{median(r['score'] for r in rows):.5f}",
            f"{len(hits)}/{len(rows)}",
            spread(hits),
            f"{max(r['peak_bytes'] for r in rows) / 2**20:.2f}",
        ]
        lines.append("| " + " | ".join(fields) + " |")
        parts = [r["stages_ms"] for r in rows]
        fractions = {k: median(p[k] / sum(p.values()) for p in parts) for k in STAGES}
        highest = max(fractions, key=fractions.get)
        fields = [
            o + " " + label,
            b,
            *[f"{median(p[k] for p in parts):.3f}" for k in STAGES],
            f"{highest} {fractions[highest]:.0%}",
        ]
        detail.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines + detail) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    (folder / "population.md").write_text(render(folder), encoding="utf-8")
