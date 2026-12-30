"""Learn on development, then lock evaluation choices before scoring."""

import json
from statistics import mean, median

from benchmarks.noisy.analysis import require, write_csv
from benchmarks.noisy.run import digest

from .archive import BUDGETS, HERE, PLAN, controls, load, outcome, reconcile, restore

NS = PLAN["requests"]
METHODS = PLAN["methods"]
STEP = PLAN["checkpoint"]


def fit(paths, checks):
    def loss(m, k, n):
        def relative(b, p):
            result = outcome(p, checks[b], n)
            return result["total"] / result["keep"]

        return mean(
            relative(b, cells[k])
            for (b, method, _), cells in paths.items()
            if method == m
        )

    settings = {}
    for m in METHODS:
        fixed = min(BUDGETS, key=lambda k: mean(loss(m, k, n) for n in NS))
        settings[m] = {"F": fixed}
        for n in NS:
            v = min(BUDGETS, key=lambda k: loss(m, k, n))
            ratios = [
                cells[v].ratio
                for (_, method, _), cells in paths.items()
                if method == m and cells[v].ratio is not None and v > STEP
            ]
            settings[m][str(n)] = dict(
                V=v,
                threshold=median(ratios) if ratios else None,
                calibration=len(ratios),
            )
    settings["strong"] = {}
    for n in NS:
        options = [(1, 0, "keep")]
        for m in METHODS:
            v = settings[m][str(n)]["V"]
            options.append((loss(m, v, n), v, m))
        options.append((loss("grid", 36, n), 36, "grid"))
        settings["strong"][str(n)] = min(options, key=lambda item: item[:2])[2]
    return settings


def decide(n, table, paid=None):
    entry = table[str(n)]
    v, threshold = entry["V"], entry["threshold"]
    if v <= STEP:
        return v, "pass"
    require(
        paid is not None and len(paid.ids) == STEP, "Expected four paid observations"
    )
    if threshold is None or paid.ratio is None:
        return v, "missing"
    if paid.ratio <= threshold:
        return STEP, "stop"
    return v, "continue"


def choices(paths, settings):
    for (b, m, s), cells in sorted(paths.items()):
        if m == "grid":
            yield dict(
                block=b,
                method=m,
                seed=s,
                N=0,
                A=36,
                reason="grid",
                winner=cells[36].winner,
            )
            continue
        for n in NS:
            table = settings[m]
            v = table[str(n)]["V"]
            a, reason = decide(n, table, cells[STEP] if v > STEP else None)
            yield dict(
                block=b,
                method=m,
                seed=s,
                N=n,
                A=a,
                reason=reason,
                winner=cells[a].winner,
            )


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def freeze(directory):
    development = load("development")
    train, checks = restore(development), controls(development)
    reconcile(development, train, checks)
    settings = fit(train, checks)
    save(directory / "settings.json", settings)
    paths = restore(load("evaluation"))
    write_csv(directory / "choices.csv", list(choices(paths, settings)))
    # Original lock covers method budgets and the full grid.
    write_csv(
        directory / "winners.csv",
        [
            dict(
                block=b,
                method=m,
                seed=s,
                **{str(k): p.winner for k, p in cells.items()},
            )
            for (b, m, s), cells in sorted(paths.items())
            if m != "grid"
        ],
    )
    files = [HERE / "protocol.json", HERE / "inputs.json"] + [
        directory / name for name in ("settings.json", "choices.csv", "winners.csv")
    ]
    save(directory / "lock.json", {p.name: digest(p) for p in files})

    # Review supplement. Keep the original v1 lock byte-for-byte unchanged.
    write_csv(
        directory / "grid_time.csv",
        [
            dict(block=b, trials=len(cells["time"].ids), winner=cells["time"].winner)
            for (b, m, _), cells in sorted(paths.items())
            if m == "grid"
        ],
    )
    save(
        directory / "grid_lock.json",
        {name: digest(directory / name) for name in ("lock.json", "grid_time.csv")},
    )


if __name__ == "__main__":
    freeze(HERE)
