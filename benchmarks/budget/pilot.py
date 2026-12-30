"""Rebuild compact summaries. All costs in ns, all gains in fractions."""

import csv
import json
from collections import defaultdict
from statistics import mean, median
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.noisy.analysis import require, write_csv
from benchmarks.noisy.run import digest

from .archive import HERE, PLAN, BUDGETS, load, restore, controls, reconcile, outcome
from .diagnostics import equal_calls, history_summary, fit_skip, launch_summary
from .policy import freeze, NS, STEP, METHODS, save

CONTRASTS = (
    "A/V",
    "V/F",
    "A/strong",
    "V/strong",
    "A/0",
    "V/0",
    "F/0",
    "A/20",
    "V/20",
    "A/grid",
    "V/grid",
    "restricted/V",
    "oracle/V",
    "strong/0",
)


def locked():
    with TemporaryDirectory() as tmp:
        freeze(Path(tmp))
        for name in ("lock.json", "grid_lock.json"):
            require(
                digest(Path(tmp) / name) == digest(HERE / name),
                f"Replay differs from {name}",
            )
            for filename, value in json.loads((HERE / name).read_text()).items():
                require(digest(HERE / filename) == value, f"Changed {filename}")
    with (HERE / "choices.csv").open() as f:
        actions = {
            (int(r["block"]), r["method"], int(r["seed"]), int(r["N"])): int(r["A"])
            for r in csv.DictReader(f)
        }
    return json.loads((HERE / "settings.json").read_text()), actions


def scenarios():
    for factor in PLAN["actual_factors"]:
        yield factor, 0
    for calls in PLAN["confirmation_calls"][1:]:
        yield 1, calls


def records(paths, checks, settings, actions, factor, calls):
    for b, control in checks.items():
        for n in NS:
            actual = int(factor * n)

            def price(p):
                return dict(
                    **outcome(p, control, actual, calls),
                    work=p.work,
                    coord=p.coordinator,
                    trials=len(p.ids),
                    winner=p.winner,
                    errors=p.errors,
                    over=p.violations,
                )

            grid = {str(k): price(p) for k, p in paths[b, "grid", 0].items()}
            yield (b, "grid", 0, n), grid
            for s in PLAN["seeds"]:
                panel = {}
                for m in METHODS:
                    row = {str(k): price(p) for k, p in paths[b, m, s].items()}
                    v = settings[m][str(n)]["V"]
                    options = [STEP, v] if v > STEP else [v]

                    def best(keys):
                        return min(
                            (row[str(k)] for k in keys), key=lambda x: x["total"]
                        )

                    row.update(
                        F=row[str(settings[m]["F"])],
                        V=row[str(v)],
                        A=row[str(actions[b, m, s, n])],
                        oracle=best(BUDGETS),
                        restricted=best(options),
                        grid=grid["36"],
                    )
                    panel[m] = row
                leader = settings["strong"][str(n)]
                for m, row in panel.items():
                    row["strong"] = (
                        row["0"]
                        if leader == "keep"
                        else grid["36"]
                        if leader == "grid"
                        else panel[leader]["V"]
                    )
                    yield (b, m, s, n), row


def blocks(values):
    grouped = defaultdict(lambda: defaultdict(list))
    for (b, _, _, n), value in values:
        grouped[b][n].append(value)
    return [mean(mean(x) for x in volumes.values()) for volumes in grouped.values()]


def contrast(group, pair):
    left, right = pair.split("/")
    rows = [(key, r[left], r[right]) for key, r in group]
    gains = [(key, (y["total"] - x["total"]) / y["total"]) for key, x, y in rows]
    effects = blocks(gains)
    effect = mean(effects)
    loo = [(sum(effects) - x) / (len(effects) - 1) for x in effects]
    reciprocal = mean(blocks((key, 1 / y["total"]) for key, x, y in rows))
    return dict(
        pair=pair,
        gain=effect,
        median=median(effects),
        loo_min=min(loo),
        loo_max=max(loo),
        worst=min(v for _, v in gains),
        losses=sum(v < 0 for _, v in gains),
        changed_calls=sum(x["trials"] != y["trials"] for _, x, y in rows),
        changed_id=sum(x["winner"] != y["winner"] for _, x, y in rows),
        failed=sum(x["failed"] for _, x, _ in rows),
        ref_failed=sum(y["failed"] for _, _, y in rows),
        margin_ns=effect / reciprocal,
    ), effects


def summary(group, label):
    rows = [r[label] for _, r in group]
    return dict(
        policy=label,
        paths=len(rows),
        **{
            k: mean(r[k] for r in rows)
            for k in ("trials", "work", "coord", "confirmation", "total")
        },
        gain=mean(1 - r["total"] / r["keep"] for r in rows),
        **{k: sum(r[k] for r in rows) for k in ("errors", "over", "failed")},
        losses=sum(r["total"] > r["keep"] for r in rows),
    )


def bootstrap(values):
    config = PLAN["bootstrap"]
    rng = np.random.default_rng(config["seed"])
    samples = rng.choice(values, (config["draws"], len(values)))
    return np.percentile(samples.mean(axis=1), config["percentiles"]).tolist()


def run(output=HERE):
    settings, actions = locked()
    skip = fit_skip(settings)
    save(output / "skip.json", skip)
    pairs = load("evaluation")
    paths, checks = restore(pairs), controls(pairs)
    reconcile(pairs, paths, checks)
    costs, comparisons = [], []
    for factor, calls in scenarios():
        primary = (factor, calls) == (1, 0)
        data = list(records(paths, checks, settings, actions, factor, calls))
        if primary:
            save(output / "history.json", history_summary(data))
            write_csv(output / "launch.csv", list(launch_summary(data, skip)))
            write_csv(output / "equal_calls.csv", list(equal_calls(data)))
        for m in [*METHODS, "grid"]:
            for n in [*NS, "all"]:
                group = [
                    (key, r)
                    for key, r in data
                    if key[1] == m and (key[3] == n or n == "all")
                ]
                meta = dict(method=m, N=n, factor=factor, checks=calls)
                if n != "all":
                    for label in group[0][1]:
                        if label != "grid" and (
                            primary
                            or label in ("0", "F", "V", "A", "20", "36", "strong")
                        ):
                            costs.append(dict(**meta, **summary(group, label)))
                if m == "grid":
                    continue
                for pair in CONTRASTS:
                    if not primary and pair not in (
                        "A/V",
                        "V/F",
                        "A/strong",
                        "V/strong",
                        "V/0",
                        "A/0",
                    ):
                        continue
                    result, effects = contrast(group, pair)
                    comparisons.append(dict(**meta, **result))
                    if primary and n == "all" and m == "local" and pair == "A/V":
                        save(
                            output / "primary.json",
                            dict(**result, interval=bootstrap(effects), blocks=effects),
                        )
    write_csv(output / "costs.csv", costs)
    write_csv(output / "contrasts.csv", comparisons)


if __name__ == "__main__":
    run()
