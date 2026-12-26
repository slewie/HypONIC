"""Two measured panels for independent short and prompt-heavy searches."""

import argparse
import json
import random
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import median

from . import environment, measure, protocol, runner

ROOT = Path(__file__).parent

PROFILES = (runner.SHORT, runner.Profile(2048, 16))
PAIRS = (
    (64, 64),
    (128, 128),
    (256, 64),
    (256, 256),
    (512, 256),
    (512, 512),
    (1024, 512),
    (2048, 512),
)
TASKS = ("short", "long", "limited")
CAP = 900
SEEDS = (4601, 4602)


class Candidate(protocol.Setting):
    """The combined tests allow larger batches than the historical PP256 sweep."""

    def __post_init__(self):
        if (
            type(self.threads) is not int
            or self.threads < 1
            or (self.batch, self.ubatch) not in PAIRS
            or self.layers not in protocol.LAYERS
            or self.flash not in protocol.FLASH
        ):
            raise ValueError("Invalid PG setting")


def settings(threads):
    return [
        Candidate(t, b, u, layers, fa)
        for t, layers, fa, (b, u) in product(
            (2 if threads != 2 else 1, threads), protocol.LAYERS, protocol.FLASH, PAIRS
        )
    ]


def short_pair(pair):
    size = runner.SHORT.prompt + runner.SHORT.generation
    return tuple(min(size, x) for x in pair)


def ids(task, *, expanded=False):
    if task not in TASKS:
        raise ValueError("Unknown workload")
    if expanded and task != "short":
        raise ValueError("Only the short grid can be expanded")
    # Keep the last representative for each size so ID 63 remains available.
    pairs = (0, 1, 3, 7)
    if expanded:
        pairs = tuple({short_pair(pair): i for i, pair in enumerate(PAIRS)}.values())
    return [p for p in range(64) if task != "short" or p % 8 in pairs]


def design():
    return dict(
        name="pg-grid-v1",
        pairs=PAIRS,
        threads="2/default or 1/default",
        layers=protocol.LAYERS,
        flash=protocol.FLASH,
        cap=CAP,
        profiles=[asdict(p) for p in PROFILES],
        seeds=SEEDS,
        short_ids=ids("short"),
    )


def schedule():
    for k, seed in enumerate(SEEDS):
        order = ids("long")
        random.Random(seed).shuffle(order)
        for block in range(8):
            yield k, -1
            for point in order[8 * block : 8 * (block + 1)]:
                yield k, point
        yield k, -1


def collect(args):
    from . import joint

    with measure.device() as used:
        session = measure.Session(args, used, design())
        host = session.manifest["machine"]
        configs = settings(host["threads"])
        rows = []
        for i, (k, p) in enumerate(schedule()):
            setting = None if p < 0 else configs[p]
            reverse = ((p if p >= 0 else (i % 73) // 9) + k) % 2
            profiles = PROFILES[::-1] if reverse else PROFILES
            record = joint.run(session, f"grid-{i}", setting, profiles)
            row = joint.observation(record, p, k)
            if reverse:
                row["ms"] = row["ms"][::-1]
            rows.append(row)
            if p == -1:
                print(i, row["ms"], flush=True)
        measure.save(
            args.out / "grid.json", dict(machine=host, spec=design(), rows=rows)
        )


def validate(data):
    from . import joint

    if data["spec"] != json.loads(json.dumps(design())):
        raise ValueError("Incompatible grid or protocol")
    expected = list(schedule())
    if [(r["repeat"], r["point"]) for r in data["rows"]] != expected:
        raise ValueError("Missing or reordered grid rows")
    for r in data["rows"]:
        joint.validate_observation(
            r, 2, f"grid.json ID {r['point']} pass {r['repeat']}"
        )


def load(folder=ROOT):
    data = json.loads((folder / "grid.json").read_text(encoding="utf-8"))
    validate(data)
    return data


def table(data, task, k, *, expanded=False):
    """Lower is better. A memory violation never earns a finite time."""
    idx = 0 if task == "short" else 1
    allowed = set(ids(task, expanded=expanded))
    rows = [r for r in data["rows"] if r["repeat"] == k]

    def eligible(r):
        return task != "limited" or r["vram"] <= CAP

    times = {
        r["point"]: r["ms"][idx] if eligible(r) else None
        for r in rows
        if r["point"] in allowed
    }
    controls = [r for r in rows if r["point"] == -1]
    if len(controls) != 9 or set(times) != allowed:
        raise ValueError("Incomplete panel")
    default = (
        median(r["ms"][idx] for r in controls) if all(map(eligible, controls)) else None
    )
    return times, default


def winner(times):
    return min((p for p in times if times[p] is not None), key=times.get, default=None)


def changes(times, left, right):
    return [100 * (1 - times[i + right] / times[i + left]) for i in range(0, 64, 8)]


def render(data):
    from . import report

    validate(data)
    host = data["machine"]
    lines = [
        "# Separate searches by workload",
        "",
        environment.caption(host),
        "",
        f"Threads, batch, microbatch, GPU layers, Flash Attention. Control uses {host['threads']} threads.",
        "Short uses PG256+64. Long and limited use PG2048+16. Time is in ms.",
        f"Limited requires at most {CAP} MiB observed GPU use across both tests in each process.",
        "Select the best eligible point on the first pass, then look it up unchanged on the second.",
        "The second-pass minimum is a diagnostic. A dash means no eligible result.",
        "",
        "| Workload | Eligible first / second | Grid size | First pick | First ms | Checked ms | Default checked ms | Second minimum ms |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    configs = settings(host["threads"])
    for task in TASKS:
        train, _ = table(data, task, 0)
        test, base = table(data, task, 1)
        p = winner(train)
        desc = (
            "—"
            if p is None
            else f"{p} ({'/'.join(map(str, asdict(configs[p]).values()))})"
        )
        counts = [sum(v is not None for v in x.values()) for x in (train, test)]
        lines.append(
            f"| {task} | {counts[0]} / {counts[1]} | {len(train)} | {desc} | {report.shown(train.get(p))} | {report.shown(test.get(p))} | {report.shown(base)} | {report.shown(test.get(winner(test)))} |"
        )
    lines += [
        "",
        "## Short-workload pairs",
        "",
        "PG256+64 caps both sizes at 320 tokens in these measurements. The original search "
        "keeps four sizes with equal effective batch and microbatch. The expanded search "
        "keeps the last ID for each of the six effective pairs, including the default-sized pair.",
        "",
        "| ID modulo 8 | Requested | Effective | Original | Expanded |",
        "|---:|---:|---:|---:|---:|",
    ]
    for i, (b, u) in enumerate(PAIRS):
        x, y = short_pair((b, u))
        included = [
            "yes" if i in ids("short", expanded=f) else "no" for f in (False, True)
        ]
        lines.append(f"| {i} | {b}/{u} | {x}/{y} | {included[0]} | {included[1]} |")
    lines += [
        "",
        "## Matched long-workload settings",
        "",
        "Median reduction in time across eight pairs with equal threads, offload and attention. Positive values are faster.",
        "",
        "Even IDs run short first on pass one and long first on pass two. Odd IDs do the opposite. "
        "Changing parity also changes order within a pass. Single-pass differences for these pairs "
        "cannot isolate the effect of a batch setting. The last column averages each ID's two times "
        "before computing the paired reductions. This descriptive average reuses both passes.",
        "",
        "| Batch / microbatch change | First pass | Second pass | Both orders |",
        "|---|---:|---:|---:|",
    ]
    first, second = [table(data, "long", k)[0] for k in (0, 1)]
    both = {p: (t + second[p]) / 2 for p, t in first.items()}
    for a, b in [(3, 4), (4, 5), (5, 7)]:
        gains = [changes(times, a, b) for times in (first, second, both)]
        labels = [f"{x}/{y}" for x, y in (PAIRS[a], PAIRS[b])]
        results = [
            f"{median(v):+.2f}% ({sum(x > 0 for x in v)}/8 faster)" for v in gains
        ]
        lines.append(
            f"| {labels[0]} to {labels[1]} | {results[0]} | {results[1]} | {results[2]} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    runner.inputs(modes.add_parser("live"))
    modes.add_parser("replay").add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.mode == "live":
        collect(args)
    (args.out / "grid.md").write_text(
        render(load(args.out)), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
