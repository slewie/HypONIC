"""Run one local llama-bench process or read its two independent JSONL tests."""

import argparse
import json
import math
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median


@dataclass(frozen=True)
class Profile:
    prompt: int
    generation: int
    repetitions: int = 3

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in asdict(self).values()):
            raise ValueError("Expected positive token and repetition counts")


SHORT = Profile(256, 64)


def samples(row, pair, repetitions):
    if (
        not isinstance(row, dict)
        or (row.get("n_prompt"), row.get("n_gen")) != pair
        or row.get("n_depth") != 0
    ):
        raise ValueError("Unexpected token counts or depth")
    ns, rates = row.get("samples_ns"), row.get("samples_ts")
    if not all(isinstance(s, list) and len(s) == repetitions for s in (ns, rates)):
        raise ValueError("Incomplete samples")
    values = []
    for elapsed, rate in zip(ns, rates):
        if type(elapsed) is not int or elapsed <= 0 or type(rate) not in (int, float):
            raise ValueError("Invalid sample")
        value = sum(pair) * 1e9 / elapsed
        if not math.isclose(value, rate, rel_tol=1e-5):
            raise ValueError("Inconsistent nanoseconds or tokens/s")
        values.append(value)
    return values


def parse(text, profile=SHORT):
    """Derive tokens/s from integer durations, checking the rounded rate column."""
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if len(rows) != 2:
        raise ValueError("Expected one PP row and one TG row")
    result = {}
    for row, name, pair in zip(
        rows, ("pp", "tg"), ((profile.prompt, 0), (0, profile.generation))
    ):
        values = samples(row, pair, profile.repetitions)
        result[name] = median(values)
        result[name + "_range"] = [min(values), max(values)]
    result["steady_s"] = sum(sum(row["samples_ns"]) for row in rows) / 1e9
    return result


def probe(bench):
    proc = subprocess.run(
        [bench, "--help"], capture_output=True, timeout=30, check=True
    )
    help_text = (proc.stdout + proc.stderr).decode(errors="replace")
    if "jsonl" not in help_text:
        raise ValueError("This llama-bench build lacks JSONL output")
    return set(re.findall(r"--[\w-]+", help_text)) | (
        {"-pg"} if "-pg <pp,tg>" in help_text else set()
    )


def command(bench, model, flags, profile=SHORT, device="CUDA0", extra=()):
    if not model.is_file() or "," in str(model):
        raise ValueError("Expected one local GGUF file")
    args = [
        "--offline",
        "--model",
        str(model.resolve()),
        "--device",
        device,
        "--n-prompt",
        str(profile.prompt),
        "--n-gen",
        str(profile.generation),
        "--n-depth",
        "0",
        "--repetitions",
        str(profile.repetitions),
        "--cache-type-k",
        "f16",
        "--cache-type-v",
        "f16",
        "--output",
        "jsonl",
        "--progress",
        "--verbose",
        *extra,
    ]
    missing = {arg for arg in args if arg.startswith("--")} - flags
    if missing:
        raise ValueError(f"Unsupported llama-bench flags: {sorted(missing)}")
    return [str(bench.resolve()), *args]


def _capture(stream, log, marks, start):
    with stream:
        for line in stream:
            if line.startswith(b"llama-bench: benchmark "):
                marks[line.decode(errors="replace").strip().split(": ", 1)[-1]] = (
                    time.perf_counter() - start
                )
            log.write(line)


def execute(cmd, directory, timeout=30, observer=None):
    """Retain raw output even on failure. Always reap the direct child."""
    directory.mkdir(parents=True, exist_ok=False)
    marks = {}
    with (
        (directory / "raw.jsonl").open("wb") as out,
        (directory / "stderr.log").open("wb") as log,
    ):
        start = time.perf_counter()
        proc = subprocess.Popen(
            cmd, stdout=out, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL
        )
        reader = threading.Thread(
            target=_capture, args=(proc.stderr, log, marks, start)
        )
        reader.start()
        timed_out = False
        try:
            if observer:
                observer.start(proc.pid)
            proc.wait(timeout=max(0, timeout - (time.perf_counter() - start)))
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            wall = time.perf_counter() - start
            reader.join()
            if observer:
                observer.stop()
    meta = dict(
        command=cmd,
        exit_code=proc.returncode,
        timed_out=timed_out,
        wall_s=wall,
        marks=marks,
    )
    (directory / "process.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return meta


def inputs(parser):
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    args = parser.parse_args()
    cmd = command(args.bench, args.model, probe(args.bench))
    meta = execute(cmd, args.out)
    if meta["timed_out"] or meta["exit_code"]:
        parser.error(f"llama-bench failed. See {args.out / 'process.json'}")
    print(
        json.dumps(
            dict(
                wall_s=meta["wall_s"],
                **parse((args.out / "raw.jsonl").read_text(encoding="utf-8")),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
