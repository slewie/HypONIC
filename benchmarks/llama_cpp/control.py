"""Check one microbatch contrast at matched workload order within each block."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from . import environment, grid, joint, measure, runner

POINTS = [-1, 28, 29]
ORDERS = [0, 1, 1, 0]
SEED = 8261


def schedule():
    rng = random.Random(SEED)
    for k, reverse in enumerate(ORDERS):
        for point in rng.sample(POINTS, len(POINTS)):
            yield k, point, reverse


def design():
    return dict(name="review-order", seed=SEED, points=POINTS, orders=ORDERS)


def spec(host):
    settings = grid.settings(host["threads"])
    return dict(
        **design(),
        profiles=[asdict(p) for p in grid.PROFILES],
        settings=[None if p < 0 else asdict(settings[p]) for p in POINTS],
    )


def collect(args, host):
    with measure.device() as used:
        session = measure.Session(args, used, design())
        if host != session.manifest["machine"]:
            raise ValueError("Control and grid machines differ")
        settings = grid.settings(host["threads"])
        rows = []
        for k, p, reverse in schedule():
            profiles = grid.PROFILES[::-1] if reverse else grid.PROFILES
            setting = None if p < 0 else settings[p]
            record = joint.run(session, f"pg-{k}-{p}", setting, profiles)
            row = joint.observation(record, p, k)
            if reverse:
                row["ms"] = row["ms"][::-1]
            rows.append(row)
        measure.save(
            args.out / "control.json", dict(machine=host, spec=spec(host), rows=rows)
        )


def render(data, host):
    if data["machine"] != host or data["spec"] != spec(host):
        raise ValueError("Control host or protocol mismatch")
    times = {}
    for (k, p, _), row in zip(schedule(), data["rows"], strict=True):
        if (row["repeat"], row["point"]) != (k, p):
            raise ValueError("Control schedule mismatch")
        joint.validate_observation(row, 2, f"control.json ID {p} block {k}")
        times[k, p] = row["ms"][1]
    left, right = data["spec"]["settings"][1:]
    lines = [
        "# Long workload at matched profile order",
        "",
        environment.caption(host),
        "",
        f"IDs 28 and 29 share {left['threads']} threads, batch {left['batch']}, "
        f"{left['layers']} GPU layers and Flash Attention {left['flash']}. "
        f"Microbatch changes from {left['ubatch']} to {right['ubatch']}. Default is a separate control.",
        "",
        "Each block runs three separate processes in shuffled order. Within a block all processes "
        "use the same workload order. Times are PG2048+16 medians of three repetitions in ms. "
        "Positive savings favor ID 29. This post-hoc check covers one pair on one machine.",
        "",
        "| Block | First profile | Default | ID 28 | ID 29 | Saved vs 28 | Saved vs default |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for k, reverse in enumerate(ORDERS):
        default, a, b = [times[k, p] for p in POINTS]
        first = "long" if reverse else "short"
        lines.append(
            f"| {k + 1} | {first} | {default:.2f} | {a:.2f} | {b:.2f} | "
            f"{1 - b / a:+.2%} | {1 - b / default:+.2%} |"
        )
    lines += [
        "",
        f"Total cost of the 12 processes including retries: {sum(r['cost_s'] for r in data['rows']):.2f} s.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    live = modes.add_parser("live")
    runner.inputs(live)
    replay = modes.add_parser("replay")
    replay.add_argument("--out", type=Path, default=grid.ROOT)
    for mode in (live, replay):
        mode.add_argument("--source", type=Path, default=grid.ROOT)
    args = parser.parse_args()
    host = grid.load(args.source)["machine"]
    if args.mode == "live":
        collect(args, host)
    data = json.loads((args.out / "control.json").read_text(encoding="utf-8"))
    (args.out / "control.md").write_text(
        render(data, host), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
