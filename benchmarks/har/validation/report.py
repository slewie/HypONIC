"""Reconstruct choices, costs and the prespecified product screen from the archive."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, median

from ..model import require, ARCHIVE
from .design import STRATEGIES, TASKS
from .select import LIMIT, SLICES
from .transfer import audit, token, points

DATA = Path(__file__).with_name("validation.json.gz")
STUDIES = ("main", "alternate", "matched")
MEASURES = ("loss", "gain", "accuracy", "accuracy_delta", "change", "harm", "useful")


def read(path=DATA):
    with gzip.open(path) as f:
        data = json.load(f)
    meta = data["meta"]
    require(
        len(data["panels"]) == len(meta["pins"]) == 28
        and meta["archive"] == ARCHIVE
        and max(meta["estimate"], meta["seconds"]) <= LIMIT
        and data["transfer_seconds"] < 600,
        "Incomplete study or budget violation",
    )
    for i, panel in enumerate(data["panels"]):
        audit(panel, i)
        checks = panel["transfer"]["checks"]
        require(
            {token(x) for x in points(panel)} == {token(r["x"]) for r in checks}
            and len(checks) == len({token(r["x"]) for r in checks}),
            "Transfer set",
        )
        for r in checks:
            require(
                set(r["subjects"]) == set(map(str, panel["outer"]))
                and 0 <= r["accuracy"] <= 1
                and r["loss"] > 0
                and abs(mean(x[0] for x in r["subjects"].values()) - r["loss"]) < 1e-12,
                "Invalid transfer record",
            )
    return data


def pick(task, mode, study):
    # Return None to retain the incumbent.
    short = study == "matched" and mode != "Grouped"
    if mode == "Conservative":
        flag = {"main": "accept", "alternate": "accept_alt", "matched": "accept_short"}[
            study
        ]
        if not task[flag]:
            return None
        mode = "Repeated"
    return task[mode]["short" if short else "winner"]["x"]


def decisions(panel, study):
    by_x = {token(r["x"]): r for r in panel["transfer"]["checks"]}
    center = token(panel["other" if study == "alternate" else "center"]["x"])
    base = by_x[center]
    for task in panel["tasks"]:
        if study == "matched" and task["method"] != "Random":
            continue
        for mode in STRATEGIES:
            point = pick(task, mode, study)
            selected = center if point is None else token(point)
            result = by_x[selected]
            gain = 100 * (base["loss"] - result["loss"]) / base["loss"]
            yield dict(
                panel=panel["panel"],
                study=study,
                method=task["method"],
                d=task["d"],
                pair=task["pair"],
                strategy=mode,
                loss=result["loss"],
                gain=gain,
                accuracy=result["accuracy"] * 100,
                accuracy_delta=100 * (result["accuracy"] - base["accuracy"]),
                change=int(selected != center),
                harm=int(gain < -1),
                useful=int(gain > 1),
            )


def average(rows):
    return {k: mean(r[k] for r in rows) for k in MEASURES}


def by_panel(panel, study):
    rows = list(decisions(panel, study))
    for mode in STRATEGIES:
        groups = []
        for m, d in TASKS:
            if study == "matched" and m != "Random":
                continue
            group = [
                r for r in rows if (r["method"], r["d"], r["strategy"]) == (m, d, mode)
            ]
            require(len(group) == (1 if m == "Grid" else 6), "Missing paired starts")
            groups.append(average(group))
        yield dict(panel=panel["panel"], study=study, strategy=mode, **average(groups))


def aggregate(rows, mode, study, panels):
    subset = [
        r
        for r in rows
        if r["strategy"] == mode and r["study"] == study and r["panel"] in panels
    ]
    require(
        sorted(r["panel"] for r in subset) == list(panels), "Incomplete aggregation"
    )
    return average(subset)


def screen(rows, mode):
    def contrast(ids):
        a, b = [aggregate(rows, m, "main", ids) for m in (mode, "Grouped")]
        return a["gain"] - b["gain"]

    primary = range(14, 28)
    a, b = [aggregate(rows, m, "main", primary) for m in (mode, "Grouped")]
    return dict(
        vs_grouped=contrast(primary) >= 1,
        vs_center=a["gain"] > 0,
        waves=all(contrast(w) > 0 for w in (range(14, 21), range(21, 28))),
        harm=b["harm"] > 0 and a["harm"] <= 0.75 * b["harm"],
        accuracy=a["accuracy_delta"] >= -0.5 and a["accuracy"] >= b["accuracy"] - 0.5,
        earlier=contrast(range(14)) > 0,
    )


def summary(data):
    rows = [
        row
        for panel in data["panels"]
        for study in STUDIES
        for row in by_panel(panel, study)
    ]
    return rows, {m: screen(rows, m) for m in STRATEGIES[1:]}


def influence(panels):
    """Post hoc influence at fixed choices. Weight the seven tasks equally."""
    people = {}
    for panel in panels:
        by_x = {token(r["x"]): r["subjects"] for r in panel["transfer"]["checks"]}
        base = by_x[token(panel["center"]["x"])]
        for person in base:
            gains = {key: [] for key in TASKS}
            for task in panel["tasks"]:
                x = pick(task, "Conservative", "main")
                chosen = base if x is None else by_x[token(x)]
                gains[task["method"], task["d"]].append(
                    base[person][0] - chosen[person][0]
                )
            people.setdefault(int(person), []).append(
                mean(mean(v) for v in gains.values())
            )
    require(
        len(people) == 21 and all(len(v) == 4 for v in people.values()),
        "Subject exposure",
    )
    return {k: mean(v) for k, v in people.items()}


def extra(data):
    panels = data["panels"]
    lines = [
        "",
        "## Component times",
        "",
        "Medians in seconds across all panels. Search excludes diagnostics and final refit.",
        "Conservative reuses Repeated plus the participant check.",
        "",
        "| Strategy | Fold preparation | One 120-call search |",
        "|---|---:|---:|",
    ]
    for mode, part in SLICES.items():
        prep = median(sum(p["setup"][part]) for p in panels)
        search = median(
            t[mode]["seconds"]
            for p in panels
            for t in p["tasks"]
            if t["method"] != "Grid"
        )
        lines.append(f"| {mode} | {prep:.3f} | {search:.4f} |")
    lines.extend(
        [
            "",
            "## Post hoc participant influence",
            "",
            "Absolute center minus conservative loss per person, averaged across four panels and seven tasks.",
            "Other participants excludes only the indicated person from the final mean, with no refitting.",
            "",
            "| Person | New | Other participants (new) | Previous | Other participants (previous) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    new, old = influence(panels[14:]), influence(panels[:14])
    for k in sorted(new):
        values = [
            v
            for group in (new, old)
            for v in (group[k], mean(x for j, x in group.items() if j != k))
        ]
        lines.append(f"| {k} | " + " | ".join(f"{x:+.7f}" for x in values) + " |")
    return lines


def tables(data, out):
    out.mkdir(exist_ok=True, parents=True)
    rows, gates = summary(data)
    with (out / "panels.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()}
            )
    lines = [
        "# HAR validation measurements",
        "",
        "Equal weight per search task, then per panel. Gains in percent of incumbent loss.",
        "Change, harm and useful rates include all decisions. Accuracy is pooled balanced accuracy.",
        "Panel range shows mean gain per panel, in percent.",
        "",
    ]
    for title, ids, study in (
        ("New panels", range(14, 28), "main"),
        ("Previous panels", range(14), "main"),
        ("New panels, incumbent 1", range(14, 28), "alternate"),
        ("New panels, Random at 360 fold evaluations", range(14, 28), "matched"),
    ):
        lines.extend(
            [
                f"## {title}",
                "",
                "| Strategy | Loss | Gain | Panel range | Accuracy | Change | Harm | Useful |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m in STRATEGIES:
            a = aggregate(rows, m, study, ids)
            gain = [
                r["gain"]
                for r in rows
                if r["panel"] in ids and r["study"] == study and r["strategy"] == m
            ]
            lines.append(
                f"| {m} | {a['loss']:.6f} | {a['gain']:+.3f}% | {min(gain):+.2f} to {max(gain):+.2f} | "
                f"{a['accuracy']:.3f}% | {a['change']:.1%} | {a['harm']:.1%} | {a['useful']:.1%} |"
            )
        lines.append("")
    lines += [
        "## Product screen",
        "",
        "| Strategy | vs Grouped | vs center | Both waves | Harm | Accuracy | Previous panels |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, gate in gates.items():
        lines.append(
            f"| {m} | "
            + " | ".join("Pass" if x else "Fail" for x in gate.values())
            + " |"
        )
    lines += [
        "",
        "## Changes on the 518 new-panel decisions",
        "",
        "Counts below are unweighted. Only conservative rejections of changes proposed by Repeated are classified.",
        "",
    ]
    for study in ("main", "alternate"):
        pairs = [list(decisions(p, study)) for p in data["panels"][14:]]
        rejected = [
            a
            for group in pairs
            for a, b in zip(group[1::4], group[3::4])
            if a["change"] and not b["change"]
        ]
        lines.append(
            f"- {study}: {len(rejected)} rejected, {sum(r['harm'] for r in rejected)} harmful "
            f"and {sum(r['useful'] for r in rejected)} useful."
        )
    lines.extend(extra(data))
    (out / "measurements.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    tables(read(args.data), args.out)
