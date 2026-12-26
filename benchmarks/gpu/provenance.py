"""Bind measurements to one experiment, workload and frozen selection.

Digests detect accidental mixing. They are not signatures.
"""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from .protocol import (
    BUDGET,
    GENERATIONS,
    HOLDOUT,
    REPLAYS,
    SAMPLES,
    SEEDS,
    SHARED_BYTES,
    SIZES,
    SOURCES,
    TARGETS,
    WARMUP,
    grid,
)

VERSION = 2


def digest(data):
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def create(path, record):
    raw = json.dumps(record, allow_nan=False, separators=(",", ":"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(raw + "\n")


def begin(folder, environment, *, repeat=False):
    parent = None
    if repeat:
        primary = read(folder / "environment.json")
        if primary.get("protocol") != VERSION or primary.get("parent") is not None:
            raise ValueError("A repeat requires a new primary experiment")
        parent = digest(primary)
        folder = folder / "repeat"
    create(
        folder / "environment.json",
        dict(environment, protocol=VERSION, session=uuid4().hex, parent=parent),
    )


def location(folder, role, scale):
    if role in ("population", "activity"):
        return folder / f"{role}.json"
    if role not in ("source", "transfer") or scale not in SOURCES:
        raise ValueError("Unknown workload")
    prefix = "" if role == "source" and folder.name != "repeat" else role + "-"
    return folder / f"{prefix}{scale}.json"


def identity(folder, role, scale):
    env = read(folder / "environment.json")
    repeat = folder.name == "repeat"
    root = folder.parent if repeat else folder
    parent = digest(read(root / "environment.json")) if repeat else None
    if (
        env.get("protocol") != VERSION
        or env.get("parent") != parent
        or not env.get("session")
    ):
        raise ValueError("Wrong session or protocol")
    meta = dict(
        protocol=VERSION,
        session=env["session"],
        environment=digest(env),
        role=role,
        repeat=repeat,
        seeds=list(SEEDS),
    )
    if role == "activity":
        return dict(
            meta,
            sizes=[list(size) for size in SIZES],
            generations=GENERATIONS,
            objective="sphere",
            backend="compiled",
        )
    if role == "population":
        return dict(
            meta,
            sizes=[list(size) for size in SIZES],
            generations=GENERATIONS,
            targets=TARGETS,
            ensemble_seed=42,
            first_seed=777,
        )
    shape = (SOURCES if role == "source" else HOLDOUT)[scale]
    meta.update(
        scale=scale,
        shape=list(shape),
        grid=digest([asdict(t) for t in grid(scale)]),
        shared=SHARED_BYTES,
        tuning_seed=42,
        check_seeds=[1000 + s for s in SEEDS],
        dtype="fp16",
        warmup=WARMUP,
        samples=SAMPLES,
        replays=REPLAYS,
        budget=BUDGET[scale],
    )
    if repeat or role == "transfer":
        meta["selection"] = digest(frozen_selection(root, scale))
    return meta


def store_series(folder, role, data, scale=None):
    info = identity(folder, role, scale)
    create(
        location(folder, role, scale),
        dict(info=info, data=data, checksum=digest([info, data])),
    )


def load_series(folder, role, scale=None):
    path = location(folder, role, scale)
    data = read(path)
    if isinstance(data, dict) and "info" in data:
        info = identity(folder, role, scale)
        if data["info"] != info or data["checksum"] != digest([info, data["data"]]):
            raise ValueError(f"Wrong measurement identity or content in {path.name}")
        return data["data"]
    # Original logs predate session metadata. Only accept the specific archive.
    root = folder.parent if folder.name == "repeat" else folder
    pins = read(Path(__file__).with_name("archive.json"))
    if (
        digest(read(root / "environment.json")) != pins["environment.json"]
        or digest(data) != pins.get(path.relative_to(root).as_posix())
        or (folder != root and (folder / "environment.json").exists())
    ):
        raise ValueError(f"Unrecognized legacy measurements in {path.name}")
    return data


def frozen_selection(folder, scale, *, create_new=False):
    source = load_series(folder, "source", scale)
    rows = [
        {k: r[k] for k in ("method", "mode", "seed", "winner")} for r in source["runs"]
    ]
    record = dict(
        source=digest(source), info=identity(folder, "source", scale), decisions=rows
    )
    path = folder / f"selection-{scale}.json"
    if create_new and not path.exists():
        create(path, record)
    if read(path) != record:
        raise ValueError("Frozen decisions do not match source")
    return record
