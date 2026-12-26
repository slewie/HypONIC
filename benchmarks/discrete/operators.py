"""Audit what filled each proposal slot on the original development panels."""

from collections import Counter

from . import development as dev
from . import search

POLICIES = (
    "local",
    "discrete_ga",
    "memetic",
    "no_cross",
    "no_mutation",
    "uniform",
    "balanced",
    "startup",
)


def inspect(task, shape, batch, train, test, reference):
    for method in POLICIES:
        totals = Counter()
        for seed in dev.SEEDS:
            sources = []

            def trace(trials, rejected):
                sources.extend(t.source for t in trials)
                totals["rejected"] += rejected

            row = search.walk(
                shape,
                seed,
                method,
                True,
                20,
                batch,
                train.__getitem__,
                constrained=task == "limited",
                trace=trace,
            )
            if method != "startup":
                saved = reference[method, seed]
                if row["ids"] != saved["ids"][:20] or row["repairs"] != [
                    i for i in saved["repairs"] if i < 20
                ]:
                    raise ValueError(f"{task}: changed {method} path")
            else:
                totals["different"] += (
                    row["ids"][:batch] != reference["balanced", seed]["ids"][:batch]
                )
            if (
                method == "uniform"
                and row["ids"] != reference["random", seed]["ids"][:20]
            ):
                raise ValueError("Uniform control differs from Random")
            if len(sources) != 20 or row["repairs"] != [
                i for i, v in enumerate(sources) if v == "duplicate"
            ]:
                raise ValueError("Inconsistent source accounting")
            totals["initial_swaps"] += sources[:batch].count("duplicate")
            totals.update(sources[batch:])
            totals["hits"] += dev.hit(search.best(row, 20), test)
        yield method, totals


def render():
    lines = [
        "",
        "### Where the proposals came from",
        "",
        "First training direction, unique mode, ten starts. Each row has 50 initial slots and 150 later slots. "
        "Start replacements are part of the 50. The next five columns partition the 150. "
        "Rejected genetic draws are internal attempts and incur no objective calls. "
        "External swaps replace a decoded duplicate. Fallback samples an unused point when an operator runs out of proposals.",
        "",
        "| Task | Policy | Start swaps | Neighbors | Children | Fallback | External swaps | Other draws | Rejected draws | Hits / 10 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    reference = {
        (task, r["method"], r["seed"]): r
        for task, k, _, _, test, rows in dev.replay(dev.ROOT / "paths.jsonl")
        if not k and test
        for r in rows
        if r["unique"]
    }
    different = 0
    for task, k, shape, batch, _, train, test in dev.cases():
        if k or not test:
            continue
        saved = {(m, s): r for (t, m, s), r in reference.items() if t == task}
        for m, c in inspect(task, shape, batch, train, test, saved):
            different += c["different"]
            slots = [
                c[key]
                for key in (
                    "neighbor",
                    "offspring",
                    "fallback",
                    "duplicate",
                    "optimizer",
                )
            ]
            if sum(slots) != (20 - batch) * len(dev.SEEDS):
                raise ValueError("Missing or duplicate proposal slots")
            cells = " | ".join(map(str, slots))
            lines.append(
                f"| {task} | {m} | {c['initial_swaps']} | {cells} | {c['rejected']} | {c['hits']} |"
            )
    lines += [
        "",
        "Balanced uses externally supplied starts (seed + 3107). Startup runs the public "
        f'`startup="balanced"` option (seed + 4100). The first batches differed in {different} of 30 comparisons. '
        "The public option also advances the random stream for later moves. Uniform reuses the Random path. "
        "Operator effects include changes to rejection and fallback behavior. They cannot isolate the benefit of a single accepted child.",
    ]
    return lines
