"""Reproduce the development comparisons without opening RouterBench test labels."""

import argparse
import json
from itertools import product
from pathlib import Path
from statistics import mean, median

from benchmarks.llama_cpp import grid
from benchmarks.routerbench.protocol import Limits, Score

from . import search

ROOT = Path(__file__).parent
SEEDS = range(10)
REPLAY = ("short", "long", "limited")


def export(directory):
    from benchmarks.routerbench.compare import load_frozen

    frozen = load_frozen(directory)
    logs = json.loads((directory / "validation.json").read_bytes())
    (sweep,) = [s for s in logs if s["run"]["method"] == "grid"]
    scores = {}
    seconds = {}
    previous = 0.0
    for event in sweep["events"]:
        p = event["policy"]
        i = (p["vocab"] * 4 + p["alpha"]) * 43 + p["cut"]
        scores[i] = event["score"]
        seconds[i] = event["seconds"] - previous
        previous = event["seconds"]
    if set(scores) != set(range(688)):
        raise ValueError("Incomplete RouterBench sweep")
    data = dict(
        limits=frozen["limits"],
        scores=[scores[i] for i in range(688)],
        attempt_s=[seconds[i] for i in range(688)],
    )
    (ROOT / "validation.json").write_text(
        json.dumps(data) + "\n", encoding="utf-8", newline="\n"
    )


def panel(data, task, k):
    ids = grid.ids(task)
    by_id = {r["point"]: r for r in data["rows"] if r["repeat"] == k}
    return [
        (
            by_id[p]["ms"][int(task != "short")],
            max(0, by_id[p]["vram"] - grid.CAP) if task == "limited" else 0,
            by_id[p]["cost_s"],
        )
        for p in ids
    ]


def cases():
    router = json.loads((ROOT / "validation.json").read_bytes())
    limits = Limits(**router["limits"])
    raw = [Score(**s) for s in router["scores"]]
    table = [(limits.loss(s), 0, 0.0) for s in raw]
    yield "router", 0, (4, 4, 43), 10, (20, 60, 200), table, None
    data = grid.load()
    for task, k in product(REPLAY, range(2)):
        yield (
            task,
            k,
            (2, 2, 2, len(grid.ids(task)) // 8),
            5,
            ((10, 20) if task == "short" else (10, 20, 50)),
            panel(data, task, k),
            panel(data, task, 1 - k),
        )


def configurations(task, k):
    yield from search.matrix(SEEDS)
    if task != "router" and k == 0:
        for seed, method in product(SEEDS, search.ABLATIONS):
            if method != "fixed" or task == "limited":
                yield seed, True, method


def trajectories():
    for task, k, shape, batch, budgets, table, _ in cases():
        print(task, k, flush=True)
        for seed, unique, m in configurations(task, k):
            row = search.walk(
                shape,
                seed,
                m,
                unique,
                max(budgets),
                batch,
                table.__getitem__,
                constrained=task == "limited",
            )
            del row["observed"], row["width"]
            yield dict(task=task, k=k, **row)


def freeze(path):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in trajectories():
            print(json.dumps(row, separators=(",", ":")), file=out)


def verify(path):
    """Regenerate the decisions without replacing the original timings."""
    saved = map(json.loads, path.read_bytes().splitlines())
    for i, (old, new) in enumerate(zip(saved, trajectories(), strict=True), 1):
        for row in (old, new):
            del row["cpu_us"]
        if old != new:
            raise ValueError(f"Development trajectory mismatch at row {i}")
    for _ in replay(path):
        pass


def replay(path):
    rows = iter(map(json.loads, path.read_bytes().splitlines()))
    for task, k, shape, batch, budgets, table, test in cases():
        group = []
        for seed, unique, method in configurations(task, k):
            r = next(rows)
            search.check_repairs(r, batch)
            ids = r["ids"]
            if (
                (r["task"], r["k"], r["method"], r["seed"], r["unique"])
                != (task, k, method, seed, unique)
                or len(ids) != max(budgets)
                or len(r["cpu_us"]) != len(ids)
                or any(type(i) is not int or not 0 <= i < len(table) for i in ids)
                or (unique or method == "random")
                and len(set(ids)) != len(ids)
                or method != "balanced"
                and ids[:batch] != search.start(shape, seed, batch)
                or r["cpu_us"] != sorted(r["cpu_us"])
                or r["cpu_us"][0] < 0
                or abs(sum(table[p][2] for p in ids) - r["seconds"]) > 1e-5
            ):
                raise ValueError("Invalid trace")
            r["observed"] = [table[p][:2] for p in ids]
            r["width"] = 1 if method == "tpe1" else batch
            group.append(r)
        yield task, k, budgets, table, test, group
    if next(rows, None) is not None:
        raise ValueError("Extra rows")


def elapsed(r, table, n):
    return sum(table[p][2] for p in r["ids"][:n]) + r["cpu_us"][n - 1] / 1e6


def prefix(r, table, horizon):
    n = 0
    while n < len(r["ids"]):
        end = min(len(r["ids"]), n + r["width"])
        if elapsed(r, table, end) > horizon:
            break
        n = end
    return n


def hit(p, test):
    valid = [v for v, x, _ in test if v is not None and x <= 0]
    return bool(
        valid
        and p is not None
        and test[p][0] is not None
        and test[p][1] <= 0
        and 20 * round(test[p][0] * 1e6) <= 21 * round(min(valid) * 1e6)
    )


def render(path):
    from . import clocks

    timings = clocks.read()
    trees = json.loads((ROOT / "trees.json").read_bytes())
    assert len(trees) == 20 and all(
        sorted(t["unique"]) == list(range(11)) and len(t["original"]) == 60
        for t in trees
    )
    router = json.loads((ROOT / "validation.json").read_bytes())
    limits = Limits(**router["limits"])
    scores = [Score(**s) for s in router["scores"]]

    def pick(ids, target):
        return min((scores[p] for p in ids), key=lambda s: limits.rank(s, target))

    lines = [
        "# Development comparisons",
        "",
        "## Tree depth",
        "",
        "Each of 20 five-fold sweeps used 55 fits and one refit. Replaying all 11 depths with unique IWPSO "
        "after a journal interruption matched the best cross-validation value on every sweep. "
        "The original 60-slot IWPSO path costs 301 fits with refit. These are replay costs.",
        "",
        "## RouterBench validation",
        "",
        "The same 688 policies and validation outcomes are reused. The quality target minimizes cost in nanodollars "
        "at the hit floor. The price target maximizes hits at the cost cap. Counts include infeasible searches. "
        "Means use feasible selections. No test labels enter selection. "
        "Coordinator times use median elapsed time at each complete batch across three shuffled replays.",
        "",
        "| Calls | Unique | Method | Distinct | Quality feasible | Mean cost | Price feasible | Mean hits | Coordinator ms |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
        f"| 688 | yes | full sweep | 688 | 1 | {pick(range(688), 'quality').cost} | 1 | {pick(range(688), 'price').hits} | — |",
    ]
    for task, k, budgets, table, test, rows in replay(path):
        rows = [clocks.apply(timings, "development", r) for r in rows]
        seconds = median(t[2] for t in table)
        if test:
            lines += [
                "",
                f"## {task.title()}, training pass {k + 1}",
                "",
                "Hits are within 5% of the other pass minimum. The fixed horizon equals the budget times the "
                f"median training attempt ({seconds:.4f} s). Only complete feedback batches count.",
                "",
                "| Calls | Unique | Method | Distinct | External swaps | Hit / 10 | Matched time hits | Coordinator ms | Total s |",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        for n, u in product(budgets, (False, True)):
            horizon = n * seconds
            for m in search.METHODS + search.ABLATIONS:
                runs = [r for r in rows if r["method"] == m and r["unique"] == u]
                if not runs:
                    continue
                cpu = mean(r["cpu_us"][n - 1] for r in runs) / 1000
                label = "yes" if u else "no"
                start = f"| {n} | {label} | {m} | {mean(len(set(r['ids'][:n])) for r in runs):.1f} |"
                if test:
                    hits = sum(hit(search.best(r, n), test) for r in runs)
                    timed = sum(
                        hit(search.best(r, prefix(r, table, horizon)), test)
                        for r in runs
                    )
                    repairs = mean(sum(i < n for i in r["repairs"]) for r in runs)
                    lines.append(
                        f"{start} {repairs:.1f} | {hits} | {timed} | {cpu:.2f} | {mean(elapsed(r, table, n) for r in runs):.2f} |"
                    )
                else:
                    cols = []
                    for target, attr in (("quality", "cost"), ("price", "hits")):
                        picks = [pick(r["ids"][:n], target) for r in runs]
                        v = [
                            getattr(s, attr)
                            for s in picks
                            if limits.feasible(s, target)
                        ]
                        cols.extend([str(len(v)), f"{mean(v):.1f}" if v else "—"])
                    lines.append(f"{start} {' | '.join(cols)} | {cpu:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "search", "replay", "verify"))
    parser.add_argument("--router", type=Path, default=Path("build/routerbench"))
    args = parser.parse_args()
    if args.mode == "export":
        export(args.router)
        return
    path = ROOT / "paths.jsonl"
    if args.mode == "verify":
        verify(path)
        print("Verified development trajectories")
        return
    if args.mode == "search":
        freeze(path)
        return
    (ROOT / "development.md").write_text(render(path), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
