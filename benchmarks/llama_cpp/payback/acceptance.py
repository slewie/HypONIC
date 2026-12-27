"""One record per actual server process. Use paired blocks for comparisons."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from . import holdout
from . import scenario as s
from .observations import require, stats


def reason(r, t):
    if r["status"] != "ok":
        return r["status"]
    if t["ok"]:
        return "ok"
    violations = []
    if t["correct"] != s.SIZE:
        violations.append("answer")
    else:
        if t["first"] > s.TTFT_MS:
            violations.append("first")
        if t["end"] > s.END_MS:
            violations.append("completion")
    if r["ram"] > s.RAM_MIB or r["vram"] > s.VRAM_MIB:
        violations.append("memory")
    return "+".join(violations) or "warmup"


def rows(data):
    for i, r in enumerate(data["runs"]):
        t = stats(r)
        k = r["key"]
        yield dict(
            block=k["block"],
            order=i,
            label=k["label"],
            point=k["point"],
            result=reason(r, t),
            correct=t["correct"],
            answered=t["answered"],
            errors=s.SIZE - t["answered"] - t["unobserved"],
            unobserved=t["unobserved"],
            correct_per_second=t["rate"],
            queue_p95_ms=t["queue"],
            first_p95_ms=t["first"],
            end_p95_ms=t["end"],
            ram_mib=r.get("ram"),
            vram_mib=r.get("vram"),
            cold_ms=r.get("cold"),
            warm_ms=r.get("warm", {}).get("ms"),
            wave_ms=r.get("wave", {}).get("ms"),
            stop_ms=r.get("stop"),
            wall_ms=r["wall"],
        )


def groups(records):
    by = defaultdict(list)
    for r in records:
        by[r["label"]].append(r)
    for items in by.values():
        require(
            [r["block"] for r in items] == list(range(s.BLOCKS)),
            "Missing acceptance block",
        )
    return dict(by)


def leave_one_out(values):
    require(len(values) == s.BLOCKS, "Incomplete paired differences")
    return [(sum(values) - v) / (len(values) - 1) for v in values]


def spread(values):
    return f"{min(values):+.2f} to {max(values):+.2f}"


def table(by):
    lines = [
        "| Label | Eligible waves | Correct / answered | Errors / unobserved | Mean correct/s | Worst p95 first / end (ms) | Peak RAM / VRAM (MiB) | Mean rate difference [range] | Drop-one range |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, items in sorted(by.items()):
        rate = [r["correct_per_second"] for r in items]
        comparison = "— | —"
        if all(
            r["result"] == "ok"
            for group in (items, by["primary"], by["control"])
            for r in group
        ):
            diffs = [
                v - b["correct_per_second"]
                for v, b in zip(rate, by["primary"], strict=True)
            ]
            comparison = (
                f"{mean(diffs):+.2f} [{spread(diffs)}] | {spread(leave_one_out(diffs))}"
            )

        def peak(key):
            values = [r[key] for r in items]
            return "—" if None in values else f"{max(values):.1f}"

        speed = "—" if None in rate else f"{mean(rate):.2f}"
        answered = sum(r["answered"] for r in items)
        correct = sum(r["correct"] or 0 for r in items)
        accuracy = f"{correct}/{answered}" if answered else "—"
        lines.append(
            f"| {label} | {sum(r['result'] == 'ok' for r in items)}/{len(items)} "
            f"| {accuracy} | {sum(r['errors'] for r in items)} / {sum(r['unobserved'] for r in items)} | {speed} "
            f"| {peak('first_p95_ms')} / {peak('end_p95_ms')} | {peak('ram_mib')} / {peak('vram_mib')} "
            f"| {comparison} |"
        )
    return "\n".join(lines) + "\n"


def write_csv(dest, items):
    with dest.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    _, data = holdout.load(args.directory)
    records = list(rows(data))
    print(table(groups(records)))
    if args.csv:
        write_csv(args.csv, records)
