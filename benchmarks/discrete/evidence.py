"""Check local sources before export and bind the published measurement phases."""

import hashlib
import json
from dataclasses import asdict

from benchmarks.llama_cpp import joint, protocol

from . import server, transfer
from .live import finalists
from .transfer import PLAN, PROFILES, ROOT


def digest(obj):
    raw = json.dumps(
        obj, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def chain(data, name, session):
    settings = transfer.settings(name, data["machine"]["threads"])
    state = digest(
        [
            session,
            name,
            PLAN["models"][name],
            data["plan"],
            data["machine"],
            [asdict(c) for c in settings],
        ]
    )
    result = {"session": session, "configuration": state}
    for key in (
        "calibration",
        "cap",
        "pass0",
        "paths",
        "pass1",
        "live",
        "fresh",
        "server_design",
        "server",
    ):
        state = digest([state, key, data[key]])
        result[key] = state
    return result


def check(data, name, root=ROOT):
    expected = read(root / "evidence.json")[name]
    actual = chain(data, name, expected["session"])
    for key, value in actual.items():
        if expected.get(key) != value:
            raise ValueError(f"{name}: mismatched evidence for {key}")


def verify_process(root, key, row, host, settings, layers):
    folder = root / key
    saved = read(folder / "result.json")
    setting = None if row["id"] == -1 else settings[row["id"]]
    request = dict(
        id=row["id"],
        settings=asdict(setting) if setting else None,
        profiles=[asdict(p) for p in PROFILES],
    )
    if (
        saved["request"] != request
        or read(folder / "started.json") != request
        or not saved["released"]
        or saved["samples"] <= 0
        or any(
            saved[k] != row[k]
            for k in ("ms", "vram", "ram", "cost_s", "wall_s", "status")
        )
    ):
        raise ValueError(f"Changed process {key}")
    process = folder / "process"
    meta = read(process / "process.json")
    raw = list(map(json.loads, (process / "raw.jsonl").read_bytes().splitlines()))
    if (
        meta["exit_code"]
        or meta["timed_out"]
        or meta["wall_s"] != row["wall_s"]
        or any(
            t["model_filename"].replace("\\", "/").split("/")[-1] != host["model"]
            for t in raw
        )
        or joint.durations(raw, PROFILES) != row["ms"]
    ):
        raise ValueError(f"Invalid source {key}")
    log = (process / "stderr.log").read_text(encoding="utf-8", errors="replace")
    protocol.verify_config(
        raw,
        log,
        [p.prompt + p.generation for p in PROFILES],
        setting,
        host,
        total_layers=layers,
    )


def collect(root, name, data):
    manifest = read(root / "manifest.json")
    host = data["machine"]
    if (
        manifest["name"] != name
        or manifest["plan"] != PLAN
        or any(host[k] != manifest["hardware"][k] for k in ("gpu", "driver"))
        or host["build"] != "b13368"
        or host["backend"] != "CUDA"
    ):
        raise ValueError("Measurement environment changed")
    first = root / "first.json"
    frozen = read(root / "paths.json")
    if (
        frozen["first"] != protocol.digest(first)
        or frozen["rows"] != data["paths"]
        or read(root / "cap.json")
        != dict(calibration=data["calibration"], cap=data["cap"])
        or read(root / "finalists.json") != finalists(data)
        or read(root / "server-design.json") != data["server_design"]
    ):
        raise ValueError("Changed inputs or finalists")
    keys = ["plan", "machine", "calibration", "cap", "pass0"]
    for file, extra in (
        ("first", []),
        ("panels", ["paths", "pass1"]),
        ("verified", ["live", "fresh"]),
    ):
        keys += extra
        if read(root / (file + ".json")) != {k: data[k] for k in keys}:
            raise ValueError(f"Changed {file} phase")
    settings = transfer.settings(name, host["threads"])
    layers = PLAN["models"][name]["layers"]

    def pg(key, row):
        verify_process(root, key, row, host, settings, layers)

    for r in data["calibration"]:
        pg(f"cal-{r['id']}", r)
    for k in range(2):
        for i, r in enumerate(data[f"pass{k}"]):
            pg(f"pass-{k}-{i}", r)
    for run in data["live"]:
        if read(root / f"live-{run['method']}.json") != run:
            raise ValueError("Changed live search")
        for i, r in enumerate(run["records"]):
            pg(f"live-{run['method']}-{i}", r)
    for r in data["fresh"]:
        pg(f"fresh-{r['block']}-{r['id']}", r)
    for r in data["server"]:
        seed, p = r["block"], r["id"]
        folder = root / f"server-{seed}-{p}"
        expected = dict(
            seed=seed,
            id=p,
            order=[t["index"] for t in r["rows"]],
            options=[] if p == -1 else settings[p].options(),
        )
        if (
            read(folder / "started.json") != expected
            or read(folder / "result.json") != r
        ):
            raise ValueError("Server result or settings changed")
        log = (folder / "server.log").read_text(encoding="utf-8", errors="replace")
        server.verify(log, settings[p], host, layers, p == -1)
    return chain(data, name, digest(manifest))
