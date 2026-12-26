"""Serial subprocess measurements with a crash-visible local journal."""

import argparse
import json
import os
import random
import re
import sqlite3
import tempfile
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path
from statistics import median

from . import environment, protocol, runner
from .environment import wait_release


@contextmanager
def exclusive(path):
    # A process-scoped lock shared across output directories, including on interruption.
    with closing(sqlite3.connect(path, timeout=0)) as db:
        db.execute("BEGIN IMMEDIATE")
        yield


@contextmanager
def device():
    import pynvml as nv

    with exclusive(Path(tempfile.gettempdir()) / "hyponic-llama-cuda0.lock"):
        nv.nvmlInit()
        try:
            if nv.nvmlDeviceGetCount() != 1:
                raise ValueError("This protocol requires one physical NVIDIA GPU")
            handle = nv.nvmlDeviceGetHandleByIndex(0)

            def used():
                try:
                    return nv.nvmlDeviceGetMemoryInfo(handle).used / 2**20
                except nv.NVMLError:
                    return None

            yield used
        finally:
            nv.nvmlShutdown()


class Peaks:
    def __init__(self, used):
        self.used = used
        self.done = threading.Event()
        self.ram = self.vram = None
        self.count = 0

    def start(self, pid):
        self.worker = threading.Thread(target=self.sample, args=(pid,))
        self.worker.start()

    def sample(self, pid):
        import psutil

        ram = vram = 0
        try:
            child = psutil.Process(pid)
            while not self.done.is_set():
                info = child.memory_info()
                current = self.used()
                if current is None:
                    return
                ram = max(ram, getattr(info, "peak_wset", info.rss) / 2**20)
                vram = max(vram, current)
                self.count += 1
                self.done.wait(0.01)
        except psutil.NoSuchProcess:
            pass
        except psutil.Error:
            return
        if self.count >= 2:
            self.ram, self.vram = ram, vram

    def stop(self):
        self.done.set()
        self.worker.join()


def classify(meta, text, log, profile, setting, ram, vram, machine=None):
    failure = process_failure(meta, log)
    if failure:
        return failure
    return throughput(meta, text, log, profile, setting, ram, vram, machine)


def process_failure(meta, log):
    if meta["timed_out"]:
        return dict(status="timeout")
    if meta["exit_code"]:
        oom = re.search(
            r"out of memory|failed to allocate|cudaErrorMemoryAllocation|bad_alloc",
            log,
            re.I,
        )
        return dict(status="oom" if oom else "crash")
    return None


def throughput(meta, text, log, profile, setting, ram, vram, machine):
    try:
        values = runner.parse(text, profile)
        protocol.verify(text, log, profile, setting, machine)
        marks = meta["marks"]
        setup = warmup = 0
        for index, name in enumerate(("prompt", "generation"), 1):
            prefix = f"benchmark {index}/2: "
            warm = marks[prefix + f"warmup {name} run"]
            setup += warm - marks[prefix + "starting"]
            warmup += marks[prefix + f"{name} run 1/{profile.repetitions}"] - warm
    except (ValueError, KeyError, OverflowError) as exc:
        return dict(status="parse_error", error=str(exc))
    return dict(
        status=protocol.feasibility(values["pp"], ram, vram),
        setup_s=setup,
        warmup_s=warmup,
        **values,
    )


def save(path, data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


class Session:
    def __init__(self, args, used, spec=None):
        self.args, self.used = args, used
        self.root = args.out
        self.root.mkdir(parents=True, exist_ok=True)
        self.flags = protocol.preflight(args.bench, args.model)
        if spec is None:
            from .experiment import BATCH, BUDGETS, METHODS, RECHECKS, SEEDS

            spec = dict(
                protocol="throughput-v1",
                batch=BATCH,
                budgets=BUDGETS,
                methods=METHODS,
                repeats=RECHECKS,
                seeds=SEEDS,
                order=[741, 852, 963],
            )
        identity = environment.describe(args, self.flags, used, spec)
        self.manifest = environment.bind(self.root, identity, save)
        for started in self.root.glob("*/started.json"):
            if not started.with_name("result.json").exists():
                raise RuntimeError(
                    f"Unresolved attempt in {started.parent}. Inspect it before restarting."
                )

    def measure(self, key, setting=None, profile=runner.SHORT):
        args = self.args
        if profile not in (runner.SHORT, protocol.TRANSFER) or (
            setting is not None and not setting.layers
        ):
            raise ValueError("Expected a supported CUDA profile and configuration")
        options = setting.options() if setting else ()
        cmd = runner.command(args.bench, args.model, self.flags, profile, extra=options)
        request = dict(
            profile=asdict(profile), setting=asdict(setting) if setting else None
        )

        def parse(meta, text, log, ram, vram):
            return throughput(
                meta, text, log, profile, setting, ram, vram, self.manifest["machine"]
            )

        return self.attempt(key, request, cmd, parse)

    def attempt(self, key, request, cmd, parse, timeout=30):
        path = self.root / key
        result = path / "result.json"
        if result.exists():
            record = json.loads(result.read_text(encoding="utf-8"))
            if record["request"] != request:
                raise ValueError(f"Attempt {key} changed on resume")
        else:
            start = time.perf_counter()
            path.mkdir()
            save(path / "started.json", request)
            baseline = self.used()
            peaks = Peaks(self.used)
            raw = path / "process"
            meta = runner.execute(cmd, raw, observer=peaks, timeout=timeout)
            released = wait_release(self.used, baseline)
            log = (raw / "stderr.log").read_text(encoding="utf-8", errors="replace")
            text = (raw / "raw.jsonl").read_text(encoding="utf-8", errors="replace")
            values = process_failure(meta, log)
            if not values:
                try:
                    values = parse(meta, text, log, peaks.ram, peaks.vram)
                except (ValueError, KeyError, OverflowError) as exc:
                    values = dict(status="parse_error", error=str(exc))
            record = dict(
                request=request,
                wall_s=meta["wall_s"],
                ram=peaks.ram,
                vram=peaks.vram,
                samples=peaks.count,
                released=released,
                cost_s=time.perf_counter() - start,
                **values,
            )
            save(result, record)
        protocol.validate_cost(record, result)
        if (
            record["status"] == "ok"
            and protocol.memory_status(record.get("ram"), record.get("vram")) != "ok"
        ):
            raise ValueError(f"{result}: invalid memory for successful attempt")
        if not record["released"]:
            raise RuntimeError(f"Cannot confirm memory release after {key}")
        return record


def control_summary(rows):
    speeds = [r["tg"] for r in rows if r["status"] == "ok"]
    if not speeds:
        return dict(unstable=True)
    mid = median(speeds)
    return dict(
        tg=mid,
        low=min(speeds),
        high=max(speeds),
        unstable=len(speeds) != len(rows) or max(speeds) - min(speeds) > 0.1 * mid,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runner.inputs(parser)
    args = parser.parse_args()
    with device() as used:
        session = Session(args, used)
        candidates = random.Random(42).sample(protocol.grid(), 3)
        controls = []
        for i, setting in enumerate(candidates):
            controls.append(session.measure(f"control-{i}"))
            print(controls[-1], flush=True)
            print(session.measure(f"pilot-{i}", setting), flush=True)
        print(control_summary(controls))


if __name__ == "__main__":
    main()
