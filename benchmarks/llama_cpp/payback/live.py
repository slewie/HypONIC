"""Local-only llama-server runs. Keep private launch logs outside the results."""

import argparse
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.client import HTTPConnection, HTTPException
from importlib.metadata import version
from pathlib import Path

from .. import environment, measure, protocol, serving
from . import scenario as s
from .observations import require, stats

clock = time.perf_counter_ns


def ms(start):
    return (clock() - start) / 1e6


def parse(response, start):
    first = None
    parts = []
    for line in response:
        if not line.startswith(b"data:"):
            continue
        event = json.loads(line[5:])
        chunk = event["content"]
        if "error" in event or not isinstance(chunk, str):
            raise ValueError("Invalid stream")
        if first is None and chunk.strip():
            first = ms(start)
        parts.append(chunk)
        if event["stop"] is not True:
            continue
        prompt, generated = event["tokens_evaluated"], event["tokens_predicted"]
        serving.check_tokens(prompt, generated)
        t = event["timings"]
        require(
            first is not None
            and event["truncated"] is False
            and event["stop_type"] in ("word", "eos")
            and t["cache_n"] == 0
            and (t["prompt_n"], t["predicted_n"]) == (prompt, generated),
            "Incomplete stream",
        )
        return dict(
            first=first, answer="".join(parts), prompt=prompt, generated=generated
        )
    raise ValueError("No terminal event")


def send(port, key, start, index, queued, item):
    row = dict(index=index, queued=queued)
    body = json.dumps(s.payload(item["text"]))
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    row["sent"] = ms(start)
    try:
        with closing(HTTPConnection(serving.HOST, port, timeout=3)) as client:
            client.request("POST", "/completion", body, headers)
            with client.getresponse() as response:
                if response.status != 200:
                    row["error"] = "http"
                else:
                    row.update(parse(response, start))
    except TimeoutError:
        row["error"] = "timeout"
    except (OSError, HTTPException):
        row["error"] = "transport"
    except (KeyError, ValueError, TypeError):
        row["error"] = "stream"
    row["end"] = ms(start)
    return row


def wave(port, key, items, deadline):
    start = clock()

    def client(j):
        queued = 0
        out = []
        for i in range(j, len(items), s.CLIENTS):
            if clock() > deadline:
                raise TimeoutError
            row = send(port, key, start, i, queued, items[i])
            out.append(row)
            queued = row["end"]
        return out

    with ThreadPoolExecutor(max_workers=s.CLIENTS) as pool:
        groups = list(pool.map(client, range(s.CLIENTS)))
    return dict(ms=ms(start), rows=sorted(sum(groups, []), key=lambda r: r["index"]))


def identity(args):
    import psutil

    environment.binary_version(args.server)
    require(protocol.digest(args.model) == protocol.MODEL_SHA256, "Wrong model")
    hw = environment.hardware()
    threads = psutil.cpu_count(logical=False)
    require(threads and threads > 2, "Need at least three physical CPU cores")
    return dict(
        gpu=hw["gpu"],
        driver=hw["driver"],
        memory=hw["vram"],
        threads=threads,
        backend="CUDA",
        build="b13368-7b923e60a",
        binary=protocol.digest(args.server),
        libraries=s.digest(environment.libraries(args.server.parent)),
        model="Qwen2.5-0.5B-Instruct Q4_K_M",
        weights=protocol.MODEL_SHA256,
        packages={
            name: version(name)
            for name in ("numpy", "optuna", "psutil", "nvidia-ml-py")
        },
        protocol=s.digest(s.design(threads)),
    )


def execute(args, used, host, log, point, items, deadline):
    before = used()
    require(before is not None and before < s.VRAM_MIB, "Insufficient GPU headroom")
    peaks = measure.Peaks(used)
    setting = s.setting(point, host["threads"])
    warm_items = s.documents("warm")
    result = dict(status="server", before=before)
    start = clock()
    try:
        with serving.server(args, log, setting, peaks) as (port, key):
            result["cold"] = ms(start)
            result["warm"] = wave(port, key, warm_items, deadline)
            result["wave"] = wave(port, key, items, deadline)
        result["status"] = "ok"
    except TimeoutError:
        result["status"] = "timeout"
    except (RuntimeError, OSError):
        result["status"] = "server"
    if not environment.wait_release(used, before):
        result["status"] = "release"
    result.update(wall=ms(start), ram=peaks.ram, vram=peaks.vram, samples=peaks.count)
    if result["status"] == "ok":
        result["stop"] = (
            result["wall"]
            - result["cold"]
            - result["warm"]["ms"]
            - result["wave"]["ms"]
        )
        if peaks.ram is None or peaks.vram is None:
            result["status"] = "memory"
        try:
            serving.verify(
                log.read_text(encoding="utf-8", errors="replace"),
                -1 if point == s.BASE else s.POINTS[point],
                host,
            )
        except ValueError:
            result["status"] = "settings"
    return result


def inputs():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


class Session:
    def __init__(self, args, used, stage, parent):
        self.args, self.used = args, used
        self.root = args.out / "private" / stage
        self.root.mkdir(parents=True, exist_ok=True)
        self.stage = stage
        self.runs = []
        self.started = clock()
        self.timer = self.root / "clock.json"
        previous = None
        if self.timer.exists():
            record = json.loads(self.timer.read_text(encoding="utf-8"))
            previous = record["clock"]
            require(s.digest(previous) == record["digest"], "Changed stage clock")
        else:
            require(
                not any(self.root.glob("*.json")),
                "Missing stage clock. Start a new series",
            )
        self.spent = previous["elapsed_ns"] if previous else 0
        limit = s.LIMITS[stage] * 10**9
        require(
            type(self.spent) is int and 0 <= self.spent < limit,
            "Stage time limit reached",
        )
        self.deadline = self.started + limit - self.spent
        host = identity(args)
        tag = environment.hardware()["device_hash"]
        path = args.out / "private" / "session.json"
        if not path.exists():
            require(parent is None, "Missing private session")
            measure.save(path, dict(id=uuid.uuid4().hex, device=tag, host=host))
        series = json.loads(path.read_text())
        require(
            series["device"] == tag and host == series["host"],
            "Changed device, build or workload",
        )
        if parent:
            require(
                parent["session"] == series["id"] and parent["host"] == host,
                "Mixed series",
            )
        self.header = dict(
            stage=stage,
            session=series["id"],
            host=host,
            parent=s.digest(parent) if parent else None,
        )
        if previous:
            require(
                previous["header"] == s.digest(self.header), "Changed stage identity"
            )
        # A standalone search pays for its first setup once. The stage budget
        # pays for every entry, including setup and replay on recovery.
        self.setup = previous["setup"] if previous else ms(self.started)
        self.charges = previous["charges"] if previous else {}
        self.checkpoint()

    def checkpoint(self):
        elapsed = self.spent + clock() - self.started
        state = dict(
            header=s.digest(self.header),
            elapsed_ns=elapsed,
            setup=self.setup,
            charges=self.charges,
        )
        measure.save(self.timer, dict(clock=state, digest=s.digest(state)))
        require(clock() <= self.deadline, "Stage time limit reached")

    def commit(self, path, entry, start, offset=0):
        """Price the durable result. The separate timing ledger is stage overhead."""
        require(path.name not in self.charges, "Missing committed result")
        measure.save(path, entry)
        self.charges[path.name] = max(0, ms(start) + offset)
        self.checkpoint()
        return self.charges[path.name]

    def charge(self, path):
        require(path.name in self.charges, "Unresolved charge. Start a new series")
        return self.charges[path.name]

    def attempt(self, block, label, point):
        items = s.documents(self.stage, block)
        key = dict(
            stage=self.stage,
            block=block,
            label=label,
            point=point,
            inputs=s.digest(items),
        )
        path = self.root / f"{len(self.runs):03}.json"
        identity = dict(header=s.digest(self.header), key=key)
        if path.exists():
            entry = json.loads(path.read_text())
            require(entry["identity"] == identity, "Changed replay request")
            require("run" in entry, "Unresolved attempt. Start a new series")
            run = entry["run"]
            require(
                run["key"] == key and s.digest(run) == entry["digest"],
                "Changed journal entry",
            )
            run["journal"] = self.charge(path)
        else:
            require(path.name not in self.charges, "Missing committed result")
            require(clock() + 48 * 10**9 < self.deadline, "Stage time limit reached")
            start = clock()
            measure.save(path, dict(identity=identity))
            run = execute(
                self.args,
                self.used,
                self.header["host"],
                path.with_suffix(".log"),
                point,
                items,
                self.deadline - 12 * 10**9,
            )
            run.update(key=key)
            run["journal"] = self.commit(
                path,
                dict(identity=identity, run=run, digest=s.digest(run)),
                start,
                -run["wall"],
            )
        stats(run)
        self.runs.append(run)
        require(run["status"] != "release", "GPU memory was not released")
        return run

    def finish(self, **results):
        total = (self.spent + clock() - self.started) / 1e6
        require(total <= 1000 * s.LIMITS[self.stage], "Stage time limit reached")
        data = dict(
            **self.header, elapsed=total, runs=self.runs, setup=self.setup, **results
        )
        measure.save(
            self.args.out / (self.stage + ".json"),
            dict(digest=s.digest(data), data=data),
        )
        return data


@contextmanager
def collect(args, stage, parent=None):
    require(not (args.out / (stage + ".json")).exists(), "Stage is already sealed")
    with measure.device() as used:
        session = Session(args, used, stage, parent)
        try:
            yield session
        except BaseException:
            session.checkpoint()
            raise
