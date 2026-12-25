"""Evaluate the frozen final choices on the long profile and estimate payback."""

import argparse
import math
from pathlib import Path

from . import environment, measure, protocol, report, runner
from . import experiment as exp
from .links import link


def final_choices(short):
    cases, checks = report.selection(short)
    runs = [
        (method, seed, run[-1]["elapsed_s"], best["point"] if best else None)
        for method, seed, label, run, best in cases
        if label == exp.BUDGETS[-1]
    ]
    return runs, checks


def estimate(stats, profile):
    return profile.prompt / stats["pp"] + profile.generation / stats["tg"]


def payback(cost, baseline, candidate, profile):
    if not baseline["ok"] or not candidate["ok"]:
        return None, None
    saving = estimate(baseline, profile) - estimate(candidate, profile)
    return saving, math.ceil(cost / saving) if saving > 0 else None


def transfer_report(short, long, machine=None, *, directory=report.ROOT):
    runs, checks = final_choices(short)
    points = {p for *_, p in runs if p is not None}
    transfer = report.panels(long, "transfer", points | {-1})
    lines = [
        "# Transfer without retuning",
        "",
        environment.caption(machine or environment.machine()),
        "",
        " · ".join(
            [
                link(directory, "Protocol", report.ROOT / "README.md"),
                link(
                    directory, "Short results and setting IDs", directory / "results.md"
                ),
                link(directory, "Long observations", directory / "transfer.csv"),
            ]
        ),
        "",
        "After 20 calls, keep every selected configuration, including failed confirmations.",
        "The default is measured again. PP1024 and TG128 are independent tests.",
        "Each cell shows median [min, max] of three process medians, in tokens/s.",
        "Memory shows the highest observed MiB across those processes.",
        "",
        "| ID | Long PP | Long TG | RAM | VRAM | Long eligible | Short TG gain | Long TG gain |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for p, s in transfer.items():
        name = "default" if p == -1 else p
        lines.append(
            f"| {name} | {report.span(s, 'pp')} | {report.span(s, 'tg')} | {report.shown(s.get('ram'))} | {report.shown(s.get('vram'))} | {'yes' if s['ok'] else 'no'} | {report.delta(checks[p], checks[-1])} | {report.delta(s, transfer[-1])} |"
        )
    lines += [
        "",
        "## Estimated break-even for a resident model",
        "",
        "Each row prices one independent search plus its three short confirmation runs.",
        "Shared controls and this evaluation on the second workload are experimental overhead.",
        "Savings use the difference in P/PP + G/TG between default and candidate.",
        "Positive savings give the ceiling of cost divided by savings, in equivalent requests.",
        "No payback means zero or negative savings. A dash means no eligible comparison.",
        "A short confirmation failure blocks a payback claim on both workloads.",
        "",
        "| Method | Seed | ID | Search s | Check s | Short saved ms | Short break-even | Long saved ms | Long break-even |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, seed, search_s, p in runs:
        left = f"| {method} | {seed} |"
        if p is None:
            lines.append(left + f" — | {search_s:.2f} | — | — | — | — | — |")
            continue
        validation = checks[p]["cost"]
        line = left + f" {p} | {search_s:.2f} | {validation:.2f} |"
        for panel, profile in [(checks, runner.SHORT), (transfer, protocol.TRANSFER)]:
            saving, count = payback(search_s + validation, panel[-1], panel[p], profile)
            if saving is None or not checks[p]["ok"] or not checks[-1]["ok"]:
                line += " — | — |"
            else:
                line += f" {saving * 1000:+.3f} | {count if count is not None else 'No payback'} |"
        lines.append(line)
    lines += [
        "",
        "This approximation assumes repeated warm work with the same token counts.",
        "It omits model reloads, tokenization, caching across requests, concurrency and",
        "the effect of a populated context on decoding. No end-to-end request was timed.",
        "A small difference can change sign under measurement noise.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    runner.inputs(modes.add_parser("live"))
    replay = modes.add_parser("replay")
    replay.add_argument("--out", type=Path, default=report.ROOT)
    args = parser.parse_args()
    folder = args.out
    short = report.read_csv(folder / "short.csv")
    if args.mode == "live":
        runs, _ = final_choices(short)
        points = {p for *_, p in runs if p is not None}
        with measure.device() as used:
            session = measure.Session(args, used)
            long = exp.repeat(session, points, "transfer", protocol.TRANSFER, 963)
            exp.write_csv(folder / "transfer.csv", long)
    long = report.read_csv(folder / "transfer.csv")
    (folder / "transfer.md").write_text(
        transfer_report(short, long, environment.machine(folder), directory=folder),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
