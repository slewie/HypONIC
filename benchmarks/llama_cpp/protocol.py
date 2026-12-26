"""Fixed Qwen workload, legal knobs and feasibility rules for the reference run."""

import hashlib
import json
import math
import re
import subprocess
from dataclasses import dataclass
from itertools import product

from .runner import SHORT, Profile, command, probe

MODEL_SHA256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
TRANSFER = Profile(1024, 128)
PP_FLOOR = 10_000
RAM_MIB = 2048
VRAM_MIB = 3072
THREADS = (2, 4, 6, 8)
BATCHES = ((64, 64), (128, 64), (128, 128), (256, 64), (256, 128), (256, 256))
LAYERS = (24, 25)  # 24 decoder blocks, optionally offload the output layer
FLASH = ("off", "on")


@dataclass(frozen=True)
class Setting:
    threads: int
    batch: int
    ubatch: int
    layers: int = 0
    flash: str | None = None

    def __post_init__(self):
        if not all(
            type(v) is int for v in (self.threads, self.batch, self.ubatch, self.layers)
        ):
            raise ValueError("Integer settings required")
        if self.threads not in THREADS or (self.batch, self.ubatch) not in BATCHES:
            raise ValueError("Unsupported threads or batch pair")
        if self.layers == 0 and self.flash is None:
            return
        if self.layers not in LAYERS or self.flash not in FLASH:
            raise ValueError("Invalid offload or attention mode")

    def options(self):
        args = [
            "--threads",
            str(self.threads),
            "--batch-size",
            str(self.batch),
            "--ubatch-size",
            str(self.ubatch),
            "--n-gpu-layers",
            str(self.layers),
        ]
        if self.flash:
            args.extend(["--flash-attn", self.flash])
        return args


def grid(device="CUDA0"):
    if device == "none":
        return [Setting(t, *pair) for t, pair in product(THREADS, BATCHES)]
    if device != "CUDA0":
        raise ValueError("Expected CUDA0 or none")
    return [
        Setting(t, *pair, n, f)
        for t, pair, n, f in product(THREADS, BATCHES, LAYERS, FLASH)
    ]


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def preflight(bench, model):
    if digest(model) != MODEL_SHA256:
        raise ValueError("Expected the pinned Q4_K_M model")
    flags = probe(bench)
    command(bench, model, flags, extra=grid()[0].options())
    if "--list-devices" not in flags:
        raise ValueError("Cannot verify device")
    info = subprocess.run(
        [bench, "--list-devices"], capture_output=True, check=True, timeout=30
    )
    devices = re.findall(rb"^\s*(CUDA\d+):", info.stdout + info.stderr, re.M)
    if devices != [b"CUDA0"]:
        raise ValueError("Expected one CUDA device")
    return flags


def verify(text, log, profile, setting, machine=None):
    """Check both requested options and the normalized values in verbose traces."""
    if profile not in (SHORT, TRANSFER):
        raise ValueError("Unsupported profile")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    verify_config(rows, log, (profile.prompt, profile.generation), setting, machine)


def verify_config(rows, log, limits, setting, machine, *, total_layers=25):
    default = setting is None
    device = "CUDA0" if default or setting.layers else "none"
    batch, ubatch = (2048, 512) if default else (setting.batch, setting.ubatch)
    layers = -1 if default else setting.layers
    flash = None if default else setting.flash
    expected = dict(
        build_commit="7b923e60a",
        devices=device,
        type_k="f16",
        type_v="f16",
        n_batch=batch,
        n_ubatch=ubatch,
        n_gpu_layers=layers,
        flash_attn={None: -1, "off": 0, "on": 1}[flash],
    )
    if machine is not None:
        verify_host(rows, machine, setting)
    if not default:
        expected["n_threads"] = setting.threads
    if len(rows) != len(limits) or any(
        row.get(k) != v for row in rows for k, v in expected.items()
    ):
        raise ValueError("Unexpected build, device or requested configuration")
    if (
        device == "CUDA0"
        and f"offloaded {total_layers if default else layers}/{total_layers} layers to GPU"
        not in log
    ):
        raise ValueError("Unexpected offload")
    for field, values in {
        "n_ctx": [256 * math.ceil(n / 256) for n in limits],
        "n_batch": [min(n, batch) for n in limits],
        "n_ubatch": [min(n, ubatch) for n in limits],
    }.items():
        actual = re.findall(rf"^llama_context: {field}\s+= (\d+)", log, re.M)
        if list(map(int, actual)) != values:
            raise ValueError(f"Unexpected effective {field}")
    states = re.findall(r"^llama_context: flash_attn\s+= (\w+)", log, re.M)
    if flash is None:
        states = re.findall(r"^resolve_fused_ops: Flash Attention (\w+)", log, re.M)
    mode = "disabled" if flash == "off" else "enabled"
    if states != [mode] * len(limits):
        raise ValueError("Unexpected effective attention")


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate_cost(record, label):
    wall, cost = record.get("wall_s"), record.get("cost_s")
    if not positive(wall) or not positive(cost) or wall > cost:
        raise ValueError(f"{label}: expected 0 < wall_s <= cost_s")
    for field in ("setup_s", "warmup_s", "steady_s"):
        value = record.get(field)
        if value is not None and (not positive(value) or value > wall):
            raise ValueError(f"{label}: invalid {field}")


def memory_status(ram, vram, *, gpu=True):
    peaks = (ram, vram) if gpu else (ram,)
    if not all(map(positive, peaks)):
        return "unknown_memory"
    if ram > RAM_MIB:
        return "ram_limit"
    if gpu and vram > VRAM_MIB:
        return "vram_limit"
    return "ok"


def feasibility(pp, ram, vram, *, gpu=True):
    status = memory_status(ram, vram, gpu=gpu)
    if status != "ok":
        return status
    if not math.isfinite(pp) or pp < PP_FLOOR:
        return "pp_floor"
    return "ok"


def verify_host(rows, machine, setting):
    threads = machine["threads"] if setting is None else setting.threads
    if type(threads) is not int or threads < 1:
        raise ValueError("Invalid thread count")
    for row in rows:
        if (
            row.get("n_threads") != threads
            or row.get("backends") != "CUDA"
            or row.get("gpu_info") != machine["gpu"]
            or str(row.get("cpu_info", "")).strip() != machine["cpu"]
        ):
            raise ValueError("Device or thread count changed")
