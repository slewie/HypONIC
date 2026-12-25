"""Local run identity. Only the machine description belongs in shared results."""

import hashlib
import json
import platform
import re
import subprocess
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from . import protocol, runner

REFERENCE = Path(__file__).with_name("reference.json")


def machine(directory=None):
    if directory is None or Path(directory).resolve() == REFERENCE.parent:
        path = REFERENCE
    else:
        path = Path(directory) / "manifest.json"
    identity = json.loads(path.read_text(encoding="utf-8"))
    if "machine" not in identity:
        raise ValueError(
            f"{path}: missing machine metadata, rerun with the current protocol"
        )
    return identity["machine"]


def caption(info):
    return " · ".join(info[k] for k in ("model", "gpu", "build", "backend"))


def libraries(directory):
    """Cover the shared libraries in the unpacked distribution, including CUDA."""
    return {
        p.name: protocol.digest(p)
        for p in sorted(directory.iterdir())
        if p.is_file() and re.search(r"\.dll$|\.dylib$|\.so(?:\.\d+)*$", p.name, re.I)
    }


def binary_version(binary):
    run = subprocess.run(
        [binary, "--version"], capture_output=True, timeout=30, check=True
    )
    if not re.search(rb"build 13368, commit 7b923e60a\b", run.stdout + run.stderr):
        raise ValueError("This protocol requires llama.cpp b13368 (7b923e60a)")


def hardware():
    import pynvml as nv

    handle = nv.nvmlDeviceGetHandleByIndex(0)
    return dict(
        gpu=nv.nvmlDeviceGetName(handle),
        driver=nv.nvmlSystemGetDriverVersion(),
        device_hash=hashlib.sha256(
            str(nv.nvmlDeviceGetUUID(handle)).encode()
        ).hexdigest(),
        vram=nv.nvmlDeviceGetMemoryInfo(handle).total,
    )


def describe(args, flags, used, spec):
    binary_version(args.bench)
    info = hardware()
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "smoke"
        before = used()
        result = runner.execute(runner.command(args.bench, args.model, flags), dest)

        if not wait_release(used, before) or result["exit_code"] or result["timed_out"]:
            raise ValueError("Default preflight failed")
        raw = (dest / "raw.jsonl").read_text(encoding="utf-8")
        log = (dest / "stderr.log").read_text(encoding="utf-8", errors="replace")
        runner.parse(raw)
        row = json.loads(raw.splitlines()[0])
        machine_info = dict(
            model="Qwen2.5-0.5B-Instruct Q4_K_M",
            gpu=info["gpu"],
            driver=info["driver"],
            cpu=row["cpu_info"].strip(),
            threads=row["n_threads"],
            build="llama.cpp b13368",
            backend="CUDA",
        )
        protocol.verify(raw, log, runner.SHORT, None, machine_info)
    return dict(
        schema=2,
        machine=machine_info,
        device=info["device_hash"],
        vram=info["vram"],
        binary=protocol.digest(args.bench),
        libraries=libraries(args.bench.resolve().parent),
        model=protocol.MODEL_SHA256,
        python=platform.python_version(),
        packages={
            p: version(p)
            for p in ("numpy", "numexpr", "optuna", "psutil", "nvidia-ml-py")
        },
        limits=[protocol.PP_FLOOR, protocol.RAM_MIB, protocol.VRAM_MIB],
        profiles=[asdict(runner.SHORT), asdict(protocol.TRANSFER)],
        grid=[asdict(c) for c in protocol.grid()],
        experiment=spec(machine_info) if callable(spec) else spec,
    )


def bind(root, identity, save):
    # Canonicalize tuples before comparing a JSON round trip.
    identity = json.loads(json.dumps(identity, allow_nan=False))
    path = root / "manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != identity:
            raise ValueError("Inputs changed on resume. Use a fresh output directory.")
    elif any(root.iterdir()):
        raise ValueError("Missing manifest in nonempty output directory")
    else:
        save(path, identity)
    return identity


def wait_release(used, baseline, timeout=5):
    deadline = time.monotonic() + timeout
    while baseline is not None:
        now = used()
        if now is not None and now <= baseline + 128:
            return True
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    return False
