"""Direct prompt plus decode measurements for frozen throughput finalists."""

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from statistics import median

from . import environment, experiment, measure, protocol, report, runner, transfer

PROFILES = (runner.SHORT, protocol.TRANSFER)


def job(session, profiles, options):
    if "-pg" not in session.flags:
        raise ValueError("This build lacks combined prompt and generation tests")
    reps = {p.repetitions for p in profiles}
    if len(reps) != 1:
        raise ValueError("Use the same repeat count within a process")
    cmd = runner.command(
        session.args.bench,
        session.args.model,
        session.flags,
        profiles[0],
        extra=options,
    )
    for option in ("--n-prompt", "--n-gen"):
        cmd[cmd.index(option) + 1] = "0"
    for profile in profiles:
        cmd += ["-pg", f"{profile.prompt},{profile.generation}"]
    return cmd


def durations(rows, profiles):
    values = []
    for row, p in zip(rows, profiles, strict=True):
        runner.samples(row, (p.prompt, p.generation), p.repetitions)
        values.append(median(row["samples_ns"]) / 1e6)
    return values


def run(session, key, setting, profiles):
    cmd = job(session, profiles, setting.options() if setting else ())
    request = dict(
        setting=asdict(setting) if setting else None, pg=[asdict(p) for p in profiles]
    )

    def parse(meta, text, log, ram, vram):
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        ms = durations(rows, profiles)
        protocol.verify_config(
            rows,
            log,
            [p.prompt + p.generation for p in profiles],
            setting,
            session.manifest["machine"],
        )
        return dict(status=protocol.memory_status(ram, vram), ms=ms)

    return session.attempt(key, request, cmd, parse)


def observation(record, point, repeat):
    if record["status"] != "ok":
        raise RuntimeError(f"Unusable PG observation for {point}: {record['status']}")
    return dict(
        point=point,
        repeat=repeat,
        **{k: record[k] for k in ("ms", "ram", "vram", "wall_s", "cost_s")},
    )


def schedule(points, n, seed):
    rng = random.Random(seed)
    order = sorted(set(points) | {-1})
    for k in range(n):
        rng.shuffle(order)
        for p in order:
            yield k, p


def read_source(folder):
    runs, checks = transfer.final_choices(report.read_csv(folder / "short.csv"))
    pts = {p for *_, p in runs if p is not None}
    long = report.panels(
        report.read_csv(folder / "transfer.csv"), "transfer", pts | {-1}
    )
    return runs, pts, (checks, long)


def inputs(folder):
    return {
        f: hashlib.sha256((folder / f).read_text(encoding="utf-8").encode()).hexdigest()
        for f in ("short.csv", "transfer.csv")
    }


def spec(source):
    return dict(protocol="joint-v1", source=inputs(source), seed=7142, rounds=3)


def verify_host(host, origin):
    # The original published reference predates automatic NVML labels.
    for key in ("driver", "cpu", "threads", "model", "build", "gpu", "backend"):
        a, b = host.get(key), origin.get(key)
        if key == "gpu":
            a, b = (str(v).removeprefix("NVIDIA GeForce ") for v in (a, b))
        if key == "backend" and b == "CUDA 12.4" and a == "CUDA":
            continue
        if not origin.get(key) or not host.get(key) or a != b:
            raise ValueError(f"Throughput source and joint host differ: {key}")


def collect(args):
    runs, points, _ = read_source(args.source)
    design = spec(args.source)
    with measure.device() as used:
        session = measure.Session(args, used, design)
        host = session.manifest["machine"]
        verify_host(host, environment.machine(args.source))
        rows = []
        for k, p in schedule(points, design["rounds"], design["seed"]):
            record = run(
                session,
                f"direct-{k}-{p}",
                None if p == -1 else experiment.GRID[p],
                PROFILES,
            )
            rows.append(observation(record, p, k))
            print(k, p, record["ms"], flush=True)
        measure.save(
            args.out / "joint.json", dict(machine=host, spec=design, rows=rows)
        )


def validate_observation(row, width, label):
    protocol.validate_cost(row, label)
    ms = row.get("ms")
    if (
        not isinstance(ms, list)
        or len(ms) != width
        or not all(map(protocol.positive, ms))
        or protocol.memory_status(row.get("ram"), row.get("vram")) != "ok"
    ):
        raise ValueError(f"{label}: invalid PG measurement")


def panel(rows, points, n, width, source="PG"):
    result = {}
    if {r["point"] for r in rows} != set(points) | {-1}:
        raise ValueError("Unexpected PG candidates")
    for p in set(points) | {-1}:
        subset = [r for r in rows if r["point"] == p]
        if sorted(r["repeat"] for r in subset) != list(range(n)):
            raise ValueError("Missing or repeated PG observation")
        for r in subset:
            validate_observation(r, width, f"{source} ID {p} round {r['repeat']}")
        result[p] = [
            median(values) for values in zip(*(r["ms"] for r in subset), strict=True)
        ]
    return result


def break_even(cost_s, base_ms, point_ms):
    saving = base_ms - point_ms
    return math.ceil(1000 * cost_s / saving) if saving > 0 else None


def render(data, source):
    design = spec(source)
    if data["spec"] != design:
        raise ValueError("Throughput observations or joint protocol changed")
    verify_host(data["machine"], environment.machine(source))
    runs, points, panels = read_source(source)
    if [(r["repeat"], r["point"]) for r in data["rows"]] != list(
        schedule(points, design["rounds"], design["seed"])
    ):
        raise ValueError("Unexpected joint measurement order")
    checked = panel(data["rows"], points, design["rounds"], len(PROFILES), "joint.json")
    lines = [
        "# Direct latency of frozen selections",
        "",
        environment.caption(data["machine"]),
        "",
        "Three new processes per setting. Each measures three combined prompt and decode repetitions per length.",
        "PG is the median [min, max] of process medians in ms. The estimate uses the original separate PP and TG rates.",
        "A dash indicates missing data or failed constraints. Payback prices the original search and its short checks.",
        "These synthetic timings exclude serving and tokenization. A small positive saving alone does not establish a repeatable gain.",
    ]
    for index, (stats, profile) in enumerate(zip(panels, PROFILES, strict=True)):
        lines += [
            "",
            f"## {profile.prompt} prompt and {profile.generation} generated tokens",
            "",
            "| Method | Seed | ID | PP tokens/s | TG tokens/s | Estimate ms | PG ms | Saved ms | Break-even requests |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for method, seed, cost, p in [("default", "—", 0, -1), *runs]:
            if p is None:
                lines.append(f"| {method} | {seed} | — | — | — | — | — | — | — |")
                continue
            row = stats[p]
            ms = checked[p][index]
            times = [r["ms"][index] for r in data["rows"] if r["point"] == p]
            estimate = (
                1000 * transfer.estimate(row, profile)
                if "pp" in row and "tg" in row
                else None
            )
            saving = pay = "—"
            if p != -1 and all(
                st[q]["ok"] for st in (stats, panels[0]) for q in (-1, p)
            ):
                base = checked[-1][index]
                saving = f"{base - ms:+.2f}"
                pay = break_even(cost + panels[0][p]["cost"], base, ms) or "No payback"
            lines.append(
                f"| {method} | {seed} | {p} | {report.shown(row.get('pp'))} | {report.shown(row.get('tg'))} | {report.shown(estimate)} | {ms:.2f} [{min(times):.2f}, {max(times):.2f}] | {saving} | {pay} |"
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    live = modes.add_parser("live")
    runner.inputs(live)
    replay = modes.add_parser("replay")
    replay.add_argument("--out", type=Path, default=report.ROOT)
    for mode in (live, replay):
        mode.add_argument("--source", type=Path, default=report.ROOT)
    args = parser.parse_args()
    if args.mode == "live":
        collect(args)
    data = json.loads((args.out / "joint.json").read_text(encoding="utf-8"))
    (args.out / "joint.md").write_text(
        render(data, args.source), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
