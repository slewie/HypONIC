"""Collect paired GPU panels and freeze selections before measuring pass two."""

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from benchmarks.llama_cpp import environment, joint, measure, protocol, runner

from . import search

ROOT = Path(__file__).parent
PLAN = json.loads((ROOT / "protocol.json").read_bytes())
PROFILES = tuple(
    runner.Profile(*pair, PLAN["repetitions"]) for pair in PLAN["profiles"]
)
TASKS = ("long", "decode", "limited")
SEEDS = range(PLAN["seeds"][0], PLAN["seeds"][1] + 1)


def text_digest(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


class Setting(protocol.Setting):
    def __post_init__(self):
        if (
            self.layers < 1
            or self.flash not in protocol.FLASH
            or [self.batch, self.ubatch] not in PLAN["pairs"]
        ):
            raise ValueError("Invalid transfer configuration")


def settings(name, threads):
    layers = PLAN["models"][name]["layers"]
    return [
        Setting(t, *pair, offload, fa)
        for t, offload, fa, pair in product(
            (2 if threads != 2 else 1, threads),
            (layers - 1, layers),
            protocol.FLASH,
            PLAN["pairs"],
        )
    ]


def order(seed):
    rng = random.Random(seed)
    ids = list(range(24))
    rng.shuffle(ids)
    for i, p in enumerate(ids):
        if i % PLAN["control_every"] == 0:
            yield -1
        yield p
    yield -1


def observation(row, task, cap):
    if row["status"] != "ok":
        return None, None, row["cost_s"]
    violation = max(0, row["vram"] - cap) if task == "limited" else 0
    return row["ms"][int(task == "decode")], violation, row["cost_s"]


def choices(records, cap):
    table = {r["id"]: r for r in records if r["id"] >= 0}
    if set(table) != set(range(24)):
        raise ValueError("Incomplete first pass")
    paths = []
    for task in TASKS:

        def evaluate(p):
            return observation(table[p], task, cap)

        for seed, unique, method in search.matrix(SEEDS, PLAN["methods"]):
            row = search.walk(
                PLAN["shape"],
                seed,
                method,
                unique,
                20,
                5,
                evaluate,
                constrained=task == "limited",
            )
            row["picks"] = [search.best(row, n) for n in PLAN["budgets"]]
            del row["observed"]
            paths.append(dict(task=task, **row))
    return paths


def locked(path, data):
    if path.exists():
        if json.loads(path.read_bytes()) != data:
            raise ValueError(f"Changed frozen input {path.name}")
    else:
        measure.save(path, data)
    return data


class Session(measure.Session):
    def __init__(self, args, name, used):
        self.name = name
        model = PLAN["models"][name]
        self.root = args.out / name
        self.root.mkdir(parents=True, exist_ok=True)

        def binary(name):
            path = args.bin / name
            return path if path.is_file() else path.with_suffix(".exe")

        self.args = SimpleNamespace(
            model=args.models / model["file"],
            bench=binary("llama-bench"),
            server=binary("llama-server"),
        )
        self.used = used
        self.started = time.monotonic()
        if protocol.digest(self.args.model) != model["sha256"]:
            raise ValueError("Unexpected model hash")
        for path in (self.args.bench, self.args.server):
            environment.binary_version(path)
        self.flags = runner.probe(self.args.bench)
        identity = dict(
            plan=PLAN,
            name=name,
            hardware=environment.hardware(),
            binary=protocol.digest(self.args.bench),
            server=protocol.digest(self.args.server),
            libraries=environment.libraries(args.bin),
        )
        self.manifest = environment.bind(self.root, identity, measure.save)
        for started in self.root.glob("*/started.json"):
            if not started.with_name("result.json").exists():
                raise RuntimeError(f"Unresolved process at {started.parent}")
        self.host = None
        self.configs = None
        smoke = self.pg("compatibility", -1)
        if smoke["status"] != "ok":
            raise ValueError(smoke)
        row = json.loads(
            (self.root / "compatibility/process/raw.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[0]
        )
        self.host = dict(
            gpu=identity["hardware"]["gpu"],
            driver=identity["hardware"]["driver"],
            cpu=row["cpu_info"].strip(),
            threads=row["n_threads"],
            model=model["file"],
            backend="CUDA",
            build="b13368",
        )
        self.configs = settings(name, self.host["threads"])

    def pg(self, key, p):
        if time.monotonic() - self.started > PLAN["wall_limit_s"]:
            raise TimeoutError("Measurement time exhausted")
        setting = None if p == -1 else self.configs[p]
        cmd = joint.job(self, PROFILES, setting.options() if setting else ())
        request = dict(
            id=p,
            settings=None if setting is None else asdict(setting),
            profiles=[asdict(profile) for profile in PROFILES],
        )

        def parse(meta, text, log, ram, vram):
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            times = joint.durations(rows, PROFILES)
            protocol.verify_config(
                rows,
                log,
                [p.prompt + p.generation for p in PROFILES],
                setting,
                self.host,
                total_layers=PLAN["models"][self.name]["layers"],
            )
            return dict(status=protocol.memory_status(ram, vram), ms=times)

        record = self.attempt(key, request, cmd, parse)
        if record["status"] != "ok":
            print(key, p, record["status"], record.get("error"), flush=True)
        return dict(
            id=p,
            **{
                k: record[k]
                for k in ("ms", "vram", "ram", "cost_s", "wall_s", "status")
                if k in record
            },
        )


def panels(session):
    root = session.root
    calibration = [session.pg(f"cal-{p}", p) for p in (0, -1)]
    if not all(r["status"] == "ok" for r in calibration):
        raise ValueError("Calibration failed")
    cap = int(sum(r["vram"] for r in calibration) / 2)
    locked(root / "cap.json", dict(calibration=calibration, cap=cap))
    print(session.name, "cap", cap, flush=True)
    data = dict(
        plan=text_digest(ROOT / "protocol.json"),
        machine=session.host,
        calibration=calibration,
        cap=cap,
    )
    for k, seed in enumerate(PLAN["pass_seeds"]):
        records = []
        for i, p in enumerate(order(seed)):
            row = session.pg(f"pass-{k}-{i}", p)
            records.append(row)
            if p == -1:
                print(session.name, k, i, row.get("ms"), flush=True)
        if any(r["status"] != "ok" for r in records):
            raise RuntimeError("Incomplete panel. Inspect process records.")
        data[f"pass{k}"] = records
        if k == 0:
            first = root / "first.json"
            locked(first, data)
            frozen = root / "paths.json"
            if not frozen.exists():
                measure.save(
                    frozen,
                    dict(first=protocol.digest(first), rows=choices(records, cap)),
                )
            selection = json.loads(frozen.read_bytes())
            if selection["first"] != protocol.digest(first):
                raise ValueError("Training table changed")
            data["paths"] = selection["rows"]
            if len(data["paths"]) != len(TASKS) * len(SEEDS) * 2 * len(PLAN["methods"]):
                raise ValueError("Incomplete freeze")
            print(session.name, "frozen", len(data["paths"]), flush=True)
    measure.save(root / "panels.json", data)


def inputs():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("build/m65"))
    parser.add_argument("--bin", type=Path, default=Path("build/m6/cuda0"))
    parser.add_argument("--out", type=Path, default=Path("build/m65/results"))
    parser.add_argument("--names", nargs="+", default=list(PLAN["models"]))
    return parser.parse_args()


if __name__ == "__main__":
    args = inputs()
    with measure.device() as used:
        for name in args.names:
            panels(Session(args, name, used))
