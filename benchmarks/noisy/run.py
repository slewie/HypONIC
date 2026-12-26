"""Fresh-process sweeps. Freeze all training blocks before starting any checks."""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
import uuid
from importlib.metadata import version
from pathlib import Path

from threadpoolctl import threadpool_info, threadpool_limits

from .ledger import PLAN, Ledger
from .search import compare
from .workload import BASE, CAP, GRID, TIMEOUT, Workload

ROOT = Path(__file__).resolve().parent
PHASES = ("search", "validation")


def digest(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def sources():
    base = ROOT.parents[1]
    files = [
        ROOT / name
        for name in (
            "protocol.json",
            "run.py",
            "workload.py",
            "ledger.py",
            "rules.py",
            "search.py",
        )
    ]
    files.append(ROOT.parent / "discrete" / "search.py")
    files.extend((base / "hyponic").rglob("*.py"))
    entries = [(p.relative_to(base).as_posix(), digest(p)) for p in files]
    return hashlib.sha256(json.dumps(sorted(entries)).encode()).hexdigest()


def protocol(plan):
    """Keep the analysis parameters with the observations, including tile IDs."""
    return dict(
        plan=plan, baseline_id=BASE, grid=GRID, cap_bytes=CAP, timeout_ns=TIMEOUT
    )


def schedule(seed, phase):
    rng = random.Random(seed)
    roles = (
        ("first", "repeat")
        if phase == "search"
        else ("check",) * PLAN["validation_rounds"]
    )
    yield BASE, "control"
    for role in roles:
        for i in rng.sample(range(len(GRID)), len(GRID)):
            yield i, role
        yield BASE, "control"


def environment():
    pools = [
        {
            k: p.get(k)
            for k in ("internal_api", "version", "architecture", "num_threads")
        }
        for p in threadpool_info()
        if p["user_api"] == "blas"
    ]
    if not pools or any(p["num_threads"] != 1 for p in pools):
        raise RuntimeError("Single-threaded BLAS required")
    return dict(
        python=platform.python_version(),
        machine=platform.machine(),
        cpu=platform.processor(),
        logical=os.cpu_count(),
        blas=pools,
        packages={
            p: version(p) for p in ("numpy", "optuna", "threadpoolctl", "numexpr")
        },
    )


def worker(session, series, block, phase, lock, source):
    if sources() != source:
        raise ValueError("Source changed during collection")
    seed = PLAN[series]["start"] + 2 * block + PHASES.index(phase)
    jobs = list(schedule(seed, phase))
    log = Ledger(session, block, phase, len(jobs))
    with threadpool_limits(limits=1):
        job = Workload(seed)
        info = environment()
        start = time.perf_counter_ns()
        for config, role in jobs:
            attempt = log.reserve(config, role)
            log.settle(attempt, job.measure(config))
        sweeps = time.perf_counter_ns() - start
        runs = compare(log) if phase == "search" else None
        return dict(
            seed=seed,
            input=job.digest,
            process=uuid.uuid4().hex,
            environment=info,
            lock=lock,
            sweeps_ns=sweeps,
            ledger=log.snapshot(),
            runs=runs,
        )


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def collect(series, directory):
    plan = PLAN[series]
    directory.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter_ns()
    session = uuid.uuid4().hex
    source = sources()
    lock = "-"
    meta = dict(
        series=series,
        session=session,
        source=source,
        version=PLAN["version"],
        protocol=protocol(PLAN),
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    for phase in PHASES:
        path = directory / (phase + ".jsonl")
        with path.open("x", encoding="utf-8", newline="\n") as output:
            for block in range(plan["blocks"]):
                remaining = plan["seconds"] - (time.perf_counter_ns() - start) / 1e9
                try:
                    if remaining <= 0:
                        raise TimeoutError
                    line = subprocess.check_output(
                        [
                            sys.executable,
                            "-m",
                            "benchmarks.noisy.run",
                            "--worker",
                            session,
                            series,
                            str(block),
                            phase,
                            lock,
                            source,
                        ],
                        env=dict(
                            os.environ,
                            OPENBLAS_NUM_THREADS="1",
                            OMP_NUM_THREADS="1",
                            MKL_NUM_THREADS="1",
                        ),
                        timeout=remaining,
                        text=True,
                    )
                except (subprocess.TimeoutExpired, TimeoutError):
                    save(
                        directory / "incomplete.json",
                        dict(**meta, phase=phase, completed=block),
                    )
                    raise SystemExit(
                        f"Time cap reached in {phase} after {block} blocks"
                    )
                output.write(line.strip() + "\n")
                output.flush()
                print(f"{phase} {block + 1}/{plan['blocks']}", flush=True)
        meta[phase] = digest(path)
        meta[phase + "_end_ns"] = time.perf_counter_ns() - start
        if phase == "search":
            save(directory / "frozen.json", meta)
            lock = digest(directory / "frozen.json")
    save(directory / "manifest.json", dict(**meta, lock=lock))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=6, help=argparse.SUPPRESS)
    parser.add_argument("--series", choices=["development", "evaluation"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        session, series, block, phase, lock, source = args.worker
        print(
            json.dumps(
                worker(session, series, int(block), phase, lock, source),
                separators=(",", ":"),
            )
        )
    elif args.series and args.output:
        collect(args.series, args.output)
    else:
        parser.error("Supply --series and a new --output directory.")
