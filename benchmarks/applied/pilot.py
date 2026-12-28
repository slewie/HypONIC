"""Run the development pilot only. Never read or score the final test partition."""

import argparse
import json
import platform
import subprocess
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_info

from benchmarks.compare import single_worker

from . import objectives
from .adapters import feedback_probe, search
from .protocol import PILOT_LIMIT, TASKS, VERSION, schedule


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    base = Path(__file__).parent
    names = (
        "protocol.py",
        "README.md",
        "V2.md",
        "objectives.py",
        "adapters.py",
        "pilot.py",
        "sensitivity.py",
        "report.py",
    )
    return {
        name: sha256((base / name).read_text(encoding="utf-8").encode()).hexdigest()
        for name in names
    }


def environment():
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    return dict(
        protocol=VERSION,
        base=revision.stdout.strip(),
        files=sources(),
        start=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(),
        system=platform.platform(),
        cpu=platform.processor(),
        packages={
            name: version(name)
            for name in (
                "numpy",
                "numexpr",
                "scipy",
                "scikit-learn",
                "optuna",
                "threadpoolctl",
            )
        },
        pools=[
            {k: p[k] for k in ("internal_api", "version", "num_threads")}
            for p in threadpool_info()
        ],
    )


def collect(task, emit):
    start = perf_counter()
    deadline = start + PILOT_LIMIT
    train, check, full, split = objectives.prepare(task)
    emit("split", split)
    if perf_counter() >= deadline:
        raise TimeoutError("Pilot setup deadline")
    emit("feedback_probe", feedback_probe(task))
    controls = task.controls()
    choices = []

    def begin(stage, method, params, seed=None, call_id=None):
        if perf_counter() >= deadline:
            raise TimeoutError("Pilot evaluation deadline")
        emit(
            "begin",
            dict(stage=stage, method=method, seed=seed, call_id=call_id, params=params),
        )

    for name, params in controls.items():
        begin("control", name, params)
        emit(
            "control",
            dict(name=name, **objectives.evaluate(task, train, params, deadline, emit)),
        )
        choices.append(objectives.choice(task, name, None, None, params, train, check))

    for seed, method in schedule(task):
        if perf_counter() >= deadline:
            raise TimeoutError("Pilot search deadline")
        emit("start", dict(seed=seed, method=method))
        index = 0

        def measure(params):
            nonlocal index
            index += 1
            begin("call", method, params, seed, index)
            return objectives.evaluate(task, train, params, deadline, emit)

        run = search(
            task,
            method,
            seed,
            measure,
            record=lambda row: emit("call", row),
        )
        rows = run.pop("rows")
        emit("end", run)
        if run["winner"] is not None:
            chosen = rows[run["winner"] - 1]
            choices.append(
                objectives.choice(
                    task, method, seed, chosen["id"], chosen["params"], train, check
                )
            )
        print(
            task.name,
            seed,
            method,
            len(rows),
            run["status"],
            round(perf_counter() - start, 2),
            flush=True,
        )

    # No check predictions until every choice for this task has been written.
    emit("frozen", choices)
    for frozen in choices:
        begin(
            "check",
            frozen["method"],
            frozen["params"],
            frozen["seed"],
            frozen["call_id"],
        )
        emit("check", objectives.transfer(task, train, check, frozen, deadline, emit))
    for name, params in controls.items():
        begin("calibration", name, params)
        emit(
            "calibration",
            dict(name=name, **objectives.evaluate(task, full, params, deadline, emit)),
        )
    elapsed = perf_counter() - start
    if elapsed > PILOT_LIMIT:
        raise TimeoutError(f"Pilot elapsed {elapsed:.3f}s")
    emit("finish", dict(seconds=elapsed))


def main(out):
    if out.resolve() == Path(__file__).with_name("data").resolve():
        raise FileExistsError("Reserved v1 pilot directory")
    out.mkdir(parents=True, exist_ok=False)
    with single_worker():
        manifest = environment()
        for task in TASKS:
            path = out / (task.name + ".jsonl")
            with path.open("x", encoding="utf-8", newline="\n") as journal:
                counts = dict(begun=0, finished=0, failed=0, unknown=0)

                def emit(event, data):
                    journal.write(
                        json.dumps(
                            [event, data], allow_nan=False, separators=(",", ":")
                        )
                        + "\n"
                    )
                    journal.flush()
                    if event == "begin":
                        counts["begun"] += 1
                    elif event == "fit_start":
                        counts["unknown"] += 1
                    elif event == "fit_end":
                        counts["unknown"] -= 1
                        counts["finished"] += 1
                        counts["failed"] += int(data["error"] is not None)

                emit("environment", manifest)
                started = perf_counter()
                try:
                    collect(task, emit)
                except BaseException as exc:
                    emit(
                        "aborted",
                        dict(
                            error=type(exc).__name__ + ": " + str(exc),
                            seconds=perf_counter() - started,
                            **counts,
                        ),
                    )
                    raise
    manifest["journals"] = {p.name: digest(p) for p in out.glob("*.jsonl")}
    (out / "environment.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="A new directory for the two journals")
    main(parser.parse_args().out)
