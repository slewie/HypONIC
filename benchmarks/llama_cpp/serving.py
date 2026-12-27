"""Replay a closed-loop, two-client extraction workload on a warm llama-server."""

import argparse
import hashlib
import json
import math
import os
import random
import re
import secrets
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from pathlib import Path
from statistics import median

from . import environment, grid, measure, protocol, runner
from .links import link

HOST = "127.0.0.1"
ROOT = Path(__file__).parent
DATA = ROOT / "dispatch.jsonl"
POINTS = (-1, 31, 29, 27, 11)
ROUNDS = (710, 711, 712)
CLIENTS = 2
P95_MS, RAM, VRAM = 80, 2048, 1536
LIMIT = 12
SIZE = 24


def corpus():
    items = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    if (
        len({r["code"] for r in items}) != SIZE
        or len(items) != SIZE
        or any(re.findall(r"\d{6}", r["text"]) != [r["code"]] for r in items)
    ):
        raise ValueError("Invalid dispatch corpus")
    return items


def schedule():
    for seed in ROUNDS:
        rng = random.Random(seed)
        order = rng.sample(range(SIZE), SIZE)
        for point in rng.sample(POINTS, len(POINTS)):
            yield seed, point, order


def request(text):
    prompt = (
        "<|im_start|>system\nCopy the six-digit collection code from the note. "
        "Respond with only the six digits.<|im_end|>\n<|im_start|>user\n"
        + text
        + "<|im_end|>\n<|im_start|>assistant\n"
    )
    return dict(
        prompt=prompt,
        n_predict=LIMIT,
        temperature=0,
        stream=True,
        cache_prompt=False,
        stop=["\n"],
        seed=42,
    )


def check_tokens(prompt, generated):
    if (
        type(prompt) is not int
        or type(generated) is not int
        or not 1 <= prompt <= 2048 - LIMIT
        or not 1 <= generated <= LIMIT
    ):
        raise ValueError("Unexpected token counts")


def stream(response, start, *, allow_limit=False):
    first, parts = None, []
    for line in response:
        if not line.startswith(b"data: "):
            continue
        now = time.perf_counter()
        event = json.loads(line[6:])
        if "error" in event:
            raise ValueError("Completion failed")
        if event["content"]:
            if first is None:
                first = now
            parts.append(event["content"])
        if not event["stop"]:
            continue
        prompt, generated = event["tokens_evaluated"], event["tokens_predicted"]
        check_tokens(prompt, generated)
        timing = event["timings"]
        if (
            first is None
            or event["truncated"]
            or (
                event["stop_type"] not in ("eos", "word")
                and not (allow_limit and event["stop_type"] == "limit")
            )
            or timing["cache_n"] != 0
            or timing["prompt_n"] != prompt
            or timing["predicted_n"] != generated
        ):
            raise ValueError("Incomplete or cached completion")
        return dict(
            prompt=prompt,
            generated=generated,
            answer="".join(parts),
            **({"stop_type": event["stop_type"]} if allow_limit else {}),
            ttft_ms=1000 * (first - start),
            elapsed_ms=1000 * (now - start),
        )
    raise ValueError("Missing final event")


def complete(port, key, index, item):
    body = json.dumps(request(item["text"]))
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    with closing(HTTPConnection(HOST, port, timeout=10)) as client:
        start = time.perf_counter()
        client.request("POST", "/completion", body, headers)
        with client.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Completion HTTP {response.status}")
            return dict(index=index, **stream(response, start))


def workload(port, key, items, order):
    def send(i):
        return complete(port, key, i, items[i])

    with ThreadPoolExecutor(max_workers=CLIENTS) as pool:
        list(pool.map(send, order[:CLIENTS]))
        start = time.perf_counter()
        rows = list(pool.map(send, order))
        return dict(seconds=time.perf_counter() - start, rows=rows)


def wait_ready(child, port, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError("Server exited during startup. Check server.log")
        try:
            with closing(HTTPConnection(HOST, port, timeout=1)) as client:
                client.request("GET", "/health")
                with client.getresponse() as response:
                    if response.status == 200:
                        return
        except OSError:
            pass
        time.sleep(0.1)
    raise TimeoutError("Server did not become ready")


def flags():
    return [
        "--offline",
        "--no-ui",
        "--no-slots",
        "--no-agent",
        "--no-context-shift",
        "--no-cache-prompt",
        "--cache-ram",
        "0",
        "--device",
        "CUDA0",
        "--fit",
        "off",
        "--parallel",
        str(CLIENTS),
        "--ctx-size",
        "4096",
        "--verbosity",
        "4",
    ]


@contextmanager
def server(args, log, setting, peaks):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    key = secrets.token_urlsafe(24)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
    env["LLAMA_API_KEY"] = key
    cmd = [
        args.server,
        "--model",
        args.model,
        "--host",
        HOST,
        "--port",
        str(port),
        *flags(),
        *(setting.options() if setting else ()),
    ]
    with log.open("wb") as fd:
        child = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=fd, stderr=subprocess.STDOUT, env=env
        )
        try:
            peaks.start(child.pid)
            try:
                wait_ready(child, port)
                yield port, key
            finally:
                peaks.stop()
        finally:
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def verify(log, point, machine):
    threads = machine["threads"]
    s = grid.settings(threads)[point if point >= 0 else 63]
    flash = "enabled" if s.flash == "on" else "disabled"
    required = (
        f"using device CUDA0 ({machine['gpu']})",
        f"offloaded {s.layers}/25 layers to GPU",
        f"n_threads = {s.threads} ",
        "n_slots = 2, n_ctx_slot = 2048",
        f"flash_attn = {flash}" if point >= 0 else "Flash Attention enabled",
        f"n_batch = {s.batch}\n",
        f"n_ubatch = {s.ubatch}\n",
    )
    normalized = re.sub(r"[ \t]+", " ", log)
    for expected in required:
        if expected not in normalized:
            raise ValueError(f"Missing server setting in log: {expected!r}")


def run(session, seed, point, order, items):
    path = session.root / f"server-{seed}-{point}"
    result = path / "result.json"
    machine = session.manifest["machine"]
    setting = grid.settings(machine["threads"])[point] if point >= 0 else None
    started = path / "started.json"
    frozen = dict(
        seed=seed,
        point=point,
        order=order,
        options=setting.options() if setting else [],
    )
    log = path / "server.log"
    if result.exists():
        if (
            not started.exists()
            or json.loads(started.read_text(encoding="utf-8")) != frozen
        ):
            raise ValueError(f"{path}: server request changed on resume")
        record = json.loads(result.read_text(encoding="utf-8"))
        if (record["seed"], record["point"], [r["index"] for r in record["rows"]]) != (
            seed,
            point,
            order,
        ):
            raise ValueError(f"{path}: unrelated server result")
        verify(log.read_text(encoding="utf-8", errors="replace"), point, machine)
        return record
    path.mkdir()
    measure.save(started, frozen)
    baseline = session.used()
    peaks = measure.Peaks(session.used)
    with server(session.args, log, setting, peaks) as (port, key):
        data = workload(port, key, items, order)
    if not environment.wait_release(session.used, baseline):
        raise RuntimeError("Device memory did not return to baseline")
    verify(log.read_text(encoding="utf-8", errors="replace"), point, machine)
    record = dict(seed=seed, point=point, ram=peaks.ram, vram=peaks.vram, **data)
    measure.save(result, record)
    return record


def design(machine):
    settings = grid.settings(machine["threads"])
    return dict(
        protocol="serving-v2",
        flags=flags(),
        options={str(p): settings[p].options() if p >= 0 else [] for p in POINTS},
        default=settings[63].options(),
        corpus=hashlib.sha256(DATA.read_text(encoding="utf-8").encode()).hexdigest(),
        clients=CLIENTS,
        limits=[P95_MS, RAM, VRAM],
        rounds=list(ROUNDS),
        points=list(POINTS),
        request=request(""),
    )


def collect(args):
    if args.server.resolve().parent != args.bench.resolve().parent:
        raise ValueError("Use both binaries from the same directory")
    environment.binary_version(args.server)
    items = corpus()
    with measure.device() as used:

        def spec(host):
            return dict(design(host), server=protocol.digest(args.server))

        session = measure.Session(args, used, spec)
        runs = [
            run(session, seed, point, order, items) for seed, point, order in schedule()
        ]
    machine = session.manifest["machine"]
    data = dict(machine=machine, design=design(machine), runs=runs)
    summarize(data)
    measure.save(args.out / "serving.json", data)


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def summarize(data):
    items = corpus()
    if data["design"].get("protocol") != "serving-v2":
        raise ValueError(
            "Legacy server protocol lacks resolved settings. Run in a new directory."
        )
    if data["design"] != design(data["machine"]):
        raise ValueError("Serving protocol or input texts changed")
    groups = {p: [] for p in POINTS}
    lengths = {}
    for run, (seed, point, order) in zip(data["runs"], schedule(), strict=True):
        rows = run["rows"]
        if (
            (run["seed"], run["point"]) != (seed, point)
            or [r["index"] for r in rows] != order
            or not all(positive(run[k]) for k in ("seconds", "ram", "vram"))
        ):
            raise ValueError("Invalid run or missing measurements")
        for r in rows:
            check_tokens(r["prompt"], r["generated"])
            if (
                not positive(r["ttft_ms"])
                or not positive(r["elapsed_ms"])
                or not r["ttft_ms"] <= r["elapsed_ms"] <= 1000 * run["seconds"]
                or lengths.setdefault(r["index"], r["prompt"]) != r["prompt"]
            ):
                raise ValueError("Inconsistent timing or prompt length")
        groups[point].append(run)
    results = {}
    for point, runs in groups.items():
        rows = [r for run in runs for r in run["rows"]]
        rates = [SIZE / run["seconds"] for run in runs]
        ttft = max(p95([r["ttft_ms"] for r in run["rows"]]) for run in runs)
        ram, vram = (max(run[k] for run in runs) for k in ("ram", "vram"))
        correct = sum(r["answer"].strip() == items[r["index"]]["code"] for r in rows)
        eligible = (
            ttft <= P95_MS and ram <= RAM and vram <= VRAM and correct == len(rows)
        )
        results[point] = dict(
            rates=rates,
            ttft=ttft,
            ram=ram,
            vram=vram,
            correct=correct,
            eligible=eligible,
            rows=rows,
        )
    return results


def render(data, *, directory=ROOT):
    results = summarize(data)
    scores = {p: median(r["rates"]) for p, r in results.items() if r["eligible"]}
    winner = max(scores, key=scores.get) if scores else None
    lines = [
        "# Warm server throughput",
        "",
        environment.caption(data["machine"]),
        "",
        f"{CLIENTS} clients, {SIZE} requests per round and {len(ROUNDS)} fresh servers per setting. "
        "Two warm-up requests per server are excluded.",
        f"Require exact answers, p95 time to first content at most {P95_MS} ms in each round, "
        f"process RAM up to {RAM} MiB and device memory up to {VRAM} MiB.",
        "Rates are completions per second. The table shows the largest round p95 and observed peaks across rounds.",
        "",
        "| Grid ID | Eligible | Median req/s [min, max] | p95 TTFT ms | RAM / VRAM MiB | Exact | Prompt / generated tokens |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for p, r in results.items():
        rates, rows = r["rates"], r["rows"]
        lengths = []
        for field in ("prompt", "generated"):
            counts = [row[field] for row in rows]
            lo, hi = min(counts), max(counts)
            lengths.append(str(lo) if lo == hi else f"{lo}–{hi}")
        lines.append(
            f"| {'default' if p == -1 else p} | {'yes' if r['eligible'] else 'no'} | "
            f"{median(rates):.2f} [{min(rates):.2f}, {max(rates):.2f}] | {r['ttft']:.2f} | "
            f"{r['ram']:.1f} / {r['vram']:.1f} | {r['correct']}/{len(rows)} | {' / '.join(lengths)} |"
        )
    lines += [
        "",
        "No eligible setting."
        if winner is None
        else f"Highest eligible median in these rounds: {'default' if winner == -1 else 'ID ' + str(winner)}.",
        "The same short notes recur in every round. These ranges describe this run on one host. "
        "Three rounds cannot establish a stable speedup.",
        "",
        " · ".join(
            [
                link(directory, "Protocol", ROOT / "README.md", "warm-server-workload"),
                link(directory, "Texts", DATA),
                link(directory, "Measurements", directory / "serving.json"),
            ]
        ),
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    live = modes.add_parser("live")
    runner.inputs(live)
    live.add_argument("--server", type=Path, required=True)
    modes.add_parser("replay").add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.mode == "live":
        collect(args)
    data = json.loads((args.out / "serving.json").read_text(encoding="utf-8"))
    (args.out / "serving.md").write_text(
        render(data, directory=args.out), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
