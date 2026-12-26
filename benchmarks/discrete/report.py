"""Validate and summarize the model transfer measurements without any binaries."""

import argparse
import json
import random
from math import fsum
from pathlib import Path
from statistics import median

from benchmarks.llama_cpp import environment, joint, protocol, serving

from . import evidence, search, server, transfer
from .live import finalists
from .transfer import PLAN, ROOT, SEEDS, TASKS, observation


def validate_path(row, records, cap):
    search.check_repairs(row, PLAN["batch"])
    ids = row["ids"]
    task = row.get("task", "limited")
    if len(ids) != 20 or ids[:5] != search.start(PLAN["shape"], row["seed"], 5):
        raise ValueError("Invalid budget or initial batch")
    if (row["unique"] or row["method"] == "random") and len(set(ids)) != len(ids):
        raise ValueError("Repeated proposal")
    if [r["id"] for r in records] != ids:
        raise ValueError("Wrong measurements")
    if any(not 0 <= p < 24 for p in ids):
        raise ValueError("ID out of bounds")
    if (
        not protocol.positive(row["seconds"])
        or abs(sum(r["cost_s"] for r in records) - row["seconds"]) > 1e-5
    ):
        raise ValueError("Invalid cost")
    clocks = row["cpu_us"]
    if (
        len(clocks) != 20
        or clocks != sorted(clocks)
        or any(type(v) is not int or v <= 0 for v in clocks)
        or row["width"] != (1 if row["method"] == "tpe1" else 5)
    ):
        raise ValueError("Invalid clocks")
    width = row["width"]
    if any(len(set(clocks[i : i + width])) != 1 for i in range(0, len(ids), width)):
        raise ValueError("Inconsistent batch clocks")
    actual = dict(row, observed=[observation(r, task, cap)[:2] for r in records])
    if row["picks"] != [search.best(actual, n) for n in PLAN["budgets"]]:
        raise ValueError("Changed shortlist")


def validate(data, name, root=ROOT):
    validate_structure(data, name)
    evidence.check(data, name, root)


def validate_structure(data, name):
    if (
        data["plan"] != transfer.text_digest(ROOT / "protocol.json")
        or data["machine"]["model"] != PLAN["models"][name]["file"]
    ):
        raise ValueError("Mismatched model or protocol")
    cap = data["cap"]
    cal = data["calibration"]
    if [r["id"] for r in cal] != [0, -1] or int(sum(r["vram"] for r in cal) / 2) != cap:
        raise ValueError("Invalid calibration")
    for k, seed in enumerate(PLAN["pass_seeds"]):
        if [r["id"] for r in data[f"pass{k}"]] != list(transfer.order(seed)):
            raise ValueError("Invalid panel order")
    first = {r["id"]: r for r in data["pass0"]}
    keys = (
        (task, *key) for task in TASKS for key in search.matrix(SEEDS, PLAN["methods"])
    )
    for row, key in zip(data["paths"], keys, strict=True):
        if (row["task"], row["seed"], row["unique"], row["method"]) != key:
            raise ValueError("Invalid search matrix")
        validate_path(row, [first[p] for p in row["ids"]], cap)
    methods = PLAN["methods"]
    if [r["method"] for r in data["live"]] != random.Random(PLAN["live_seed"]).sample(
        methods, len(methods)
    ):
        raise ValueError("Invalid live method order")
    for row in data["live"]:
        if row["seed"] != PLAN["live_seed"] or not row["unique"]:
            raise ValueError("Changed live seed or mode")
        validate_path(row, row["records"], cap)
        if row["wall_s"] is not None and (
            not protocol.positive(row["wall_s"])
            or row["wall_s"] + 1e-6
            < fsum(t["cost_s"] for t in row["records"]) + row["cpu_us"][-1] / 1e6
        ):
            raise ValueError("Impossible duration")
    selected = finalists(data)
    expected = [
        (k, p)
        for k in PLAN["fresh_blocks"]
        for p in random.Random(k).sample(selected, len(selected))
    ]
    if [(r["block"], r["id"]) for r in data["fresh"]] != expected:
        raise ValueError("Wrong fresh checks")
    for r in (
        cal
        + data["pass0"]
        + data["pass1"]
        + data["fresh"]
        + [r for row in data["live"] for r in row["records"]]
    ):
        if r["status"] != "ok":
            raise ValueError(f"Unusable observation {r['status']}")
        joint.validate_observation(r, 2, f"{name} ID {r['id']}")
        # At least half the repetitions reach the median on each profile.
        if r["wall_s"] + 1e-6 < (PLAN["repetitions"] // 2 + 1) * sum(r["ms"]) / 1000:
            raise ValueError("Impossible profile duration")
    legacy = data["server_design"] == server.design(legacy=True)
    notes = server.corpus()
    if not legacy and data["server_design"] != server.design():
        raise ValueError("Server inputs changed")
    for r, (seed, p, order) in zip(data["server"], server.schedule(data), strict=True):
        if (r["block"], r["id"], [t["index"] for t in r["rows"]]) != (seed, p, order):
            raise ValueError("Wrong server run")
        if (
            not all(
                protocol.positive(r[k]) for k in ("vram", "ram", "cost_s", "seconds")
            )
            or r["cost_s"] < r["seconds"]
        ):
            raise ValueError("Invalid server telemetry")
        for t in r["rows"]:
            serving.check_tokens(t["prompt"], t["generated"])
            if (
                type(t["exact"]) is not bool
                or not protocol.positive(t["ttft_ms"])
                or not protocol.positive(t["elapsed_ms"])
                or t["ttft_ms"] > t["elapsed_ms"]
            ):
                raise ValueError("Invalid server response")
            server.check_answer(t, notes[t["index"]]["code"], legacy)
        elapsed = [t["elapsed_ms"] for t in r["rows"]]
        window = r["seconds"] * 1000 + 0.001
        if (
            max(elapsed) > window
            or fsum(elapsed) > window * data["server_design"]["clients"]
        ):
            raise ValueError("Impossible server duration")


def load(name, root=ROOT):
    data = json.loads((root / f"{name}.json").read_bytes())
    validate(data, name, root)
    return data


def span(values):
    return f"{median(values):.2f} [{min(values):.2f}, {max(values):.2f}]"


def show_id(i):
    return "—" if i is None else str(i)


def summary(name, data):
    lines = [
        f"## {name.title()}",
        "",
        environment.caption(data["machine"]),
        "",
        f"Device cap {data['cap']} MiB from calibration peaks {data['calibration'][0]['vram']:.2f} and {data['calibration'][1]['vram']:.2f} MiB. "
        f"Default uses {data['machine']['threads']} threads. Effective default ID 23.",
        "",
        "| Pass | Under cap / 24 | Default long ms | Default decode ms | Best long ID (ms) | Best decode ID (ms) | Best capped long ID (ms) | Process s |",
        "|---|---:|---|---|---|---|---|---:|",
    ]
    for k in range(2):
        rows = data[f"pass{k}"]
        controls = [r for r in rows if r["id"] == -1]
        points = [r for r in rows if r["id"] != -1]
        allowed = [r for r in points if r["vram"] <= data["cap"]]
        values = [span([r["ms"][i] for r in controls]) for i in range(2)]
        for opts, i in ((points, 0), (points, 1), (allowed, 0)):
            winner = min(opts, key=lambda r: r["ms"][i], default=None)
            values.append(f"{winner['id']} ({winner['ms'][i]:.2f})" if winner else "—")
        lines.append(
            f"| {k + 1} | {len(allowed)} | {' | '.join(values)} | {sum(r['cost_s'] for r in rows):.2f} |"
        )
    lines += [
        "",
        "### Live searches",
        "",
        "One independent 20-call capped search per method with the same initial proposals. "
        "Wall time includes optimizer overhead. Confirmation cost prices all three fresh processes for the final pick. "
        "Shared picks use identical observations.",
        "",
        "| Method | ID at 10 | ID at 20 | Search wall s | Attempt s | Check s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in data["live"]:
        a, b = r["picks"]
        checks = sum(t["cost_s"] for t in data["fresh"] if t["id"] == b)
        wall = "—" if r["wall_s"] is None else f"{r['wall_s']:.2f}"
        lines.append(
            f"| {r['method']} | {show_id(a)} | {show_id(b)} | {wall} | {r['seconds']:.2f} | {checks:.2f} |"
        )
    lines += [
        "",
        "### Fresh controls and finalists",
        "",
        "Union of seed-1000 live and table choices at 10 and 20 calls for the capped task, plus default. "
        "Medians and ranges include all observations. The cap column counts feasible blocks.",
        "",
        "| ID | Long ms | Decode ms | Peak MiB | Under cap / 3 | Checks s |",
        "|---|---|---|---:|---:|---:|",
    ]
    for p in finalists(data):
        rows = [r for r in data["fresh"] if r["id"] == p]
        long, decode = [span([r["ms"][j] for r in rows]) for j in range(2)]
        lines.append(
            f"| {p} | {long} | {decode} | {max(r['vram'] for r in rows):.2f} | {sum(r['vram'] <= data['cap'] for r in rows)} | {sum(r['cost_s'] for r in rows):.2f} |"
        )
    lines += [
        "",
        "### Warm servers",
        "",
        "Default and final live IDs with two concurrent clients. Report median and range of completions/s, "
        "worst round p95 time to first content, peak memory, token ranges and exact answers. The benchmark cap "
        "applies only to the joint workloads. Incorrect replies still count as completions.",
        "",
        "These rounds reuse the same 12 notes. "
        + (
            "Only the recorded correctness flags are available. The response text cannot be rechecked."
            if data["server_design"] == server.design(legacy=True)
            else "Answer digests and stop reasons are checked against the corpus and token limit."
        ),
        "",
        "| ID | Completions/s | p95 ms | RAM / VRAM MiB | Prompt / generated | Exact |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for p in sorted({r["id"] for r in data["server"]}):
        rows = [r for r in data["server"] if r["id"] == p]
        answers = [t for r in rows for t in r["rows"]]
        ttft = max(serving.p95([t["ttft_ms"] for t in r["rows"]]) for r in rows)
        rate = span([len(r["rows"]) / r["seconds"] for r in rows])
        tokens = [
            f"{min(t[k] for t in answers)}–{max(t[k] for t in answers)}"
            for k in ("prompt", "generated")
        ]
        lines.append(
            f"| {p} | {rate} | {ttft:.2f} | {max(r['ram'] for r in rows):.2f} / {max(r['vram'] for r in rows):.2f} | {' / '.join(tokens)} | {sum(t['exact'] for t in answers)}/{len(answers)} |"
        )
    lines += [
        "",
        "### Physical measurement cost",
        "",
        "Each process counts once, including shared finalists. The total excludes compatibility checks, "
        "offline path generation and time outside the measured attempts. Server seconds include startup and shutdown.",
        "",
        "| Phase | Processes | Seconds |",
        "|---|---:|---:|",
    ]
    phases = cost_phases(data)
    for phase, rows in phases.items():
        lines.append(
            f"| {phase} | {len(rows)} | {fsum(r['cost_s'] for r in rows):.2f} |"
        )
    return lines


def cost_phases(data):
    phases = {
        "Calibration": data["calibration"],
        "Paired panels": data["pass0"] + data["pass1"],
        "Live searches": [t for row in data["live"] for t in row["records"]],
        "Fresh checks": data["fresh"],
        "Warm servers": data["server"],
    }
    phases["Total"] = [r for rows in phases.values() for r in rows]
    return phases


def verify(data):
    """Regenerate every recorded proposal using only the available training feedback."""
    name = next(
        (k for k, m in PLAN["models"].items() if m["file"] == data["machine"]["model"]),
        None,
    )
    if name is None:
        raise ValueError("Unknown model")
    validate(data, name)
    paths = transfer.choices(data["pass0"], data["cap"])
    for new, old in zip(paths, data["paths"], strict=True):
        if any(new[k] != old[k] for k in ("ids", "repairs", "picks")):
            raise ValueError("Table trajectory mismatch")
    for row in data["live"]:
        records = iter(row["records"])

        def evaluate(p):
            r = next(records)
            if r["id"] != p:
                raise ValueError("Live trajectory mismatch")
            return observation(r, "limited", data["cap"])

        replayed = search.walk(
            PLAN["shape"],
            row["seed"],
            row["method"],
            True,
            20,
            5,
            evaluate,
            constrained=True,
        )
        if replayed["repairs"] != row["repairs"]:
            raise ValueError("Live replacement mismatch")


def render():
    lines = [
        "# Transfer to two new GGUF models",
        "",
        "PG1536+24 (long) and PG128+96 (decode) share a process, with long first. "
        "Each time is a median of three repetitions. Brackets give process ranges. "
        "ID −1 is the unmodified default. See the [fixed protocol](protocol.json) and [commands](README.md).",
    ]
    physical = []
    for name in PLAN["models"]:
        data = load(name)
        physical.extend(cost_phases(data)["Total"])
        lines += ["", *summary(name, data)]
    lines += [
        "",
        "## Combined process time",
        "",
        f"Across both models, {len(physical)} measured processes took {fsum(r['cost_s'] for r in physical):,.2f} seconds. "
        "This sum uses unrounded durations and counts shared checks once.",
    ]
    return "\n".join(lines) + "\n"


def export(data):
    """Keep long arrays inspectable with one observation or trajectory per line."""

    def compact(value):
        return json.dumps(value, separators=(",", ":"), allow_nan=False)

    lines = []
    for key, value in data.items():
        if isinstance(value, list):
            body = "[\n" + ",\n".join(compact(item) for item in value) + "\n]"
        else:
            body = compact(value)
        lines.append(compact(key) + ":" + body)
    return "{\n" + ",\n".join(lines) + "\n}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.collect:
        inputs = {}
        checks = {}
        for name in PLAN["models"]:
            root = args.collect / name
            data = evidence.read(root / "result.json")
            validate_structure(data, name)
            checks[name] = evidence.collect(root, name, data)
            inputs[name] = export(data)
        inputs["evidence"] = json.dumps(checks, indent=2) + "\n"
        for name, content in inputs.items():
            (ROOT / f"{name}.json").write_text(content, encoding="utf-8", newline="\n")
    if args.verify:
        for name in PLAN["models"]:
            verify(load(name))
            print(name, "verified table and live paths")
    (ROOT / "transfer.md").write_text(render(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
