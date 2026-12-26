"""Check the transfer of frozen live choices to a two-client extraction task."""

import hashlib
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection

from benchmarks.llama_cpp import environment, measure, serving

from .transfer import PLAN, ROOT, Session, inputs, locked, text_digest

CORPUS = ROOT / "notes.jsonl"
SYSTEM = "Copy the six-digit collection code from the note. Respond with only the six digits."


def corpus():
    items = list(map(json.loads, CORPUS.read_bytes().splitlines()))
    if (
        len(items) != 12
        or len({r["code"] for r in items}) != 12
        or any(re.findall(r"\d{6}", r["text"]) != [r["code"]] for r in items)
    ):
        raise ValueError("Invalid collection codes")
    return items


def post(port, key, path, body):
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    with closing(HTTPConnection(serving.HOST, port, timeout=15)) as client:
        start = time.perf_counter()
        client.request("POST", path, json.dumps(body), headers)
        with client.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Server returned {response.status} for {path}")
            if path == "/apply-template":
                return json.loads(response.read())["prompt"]
            return serving.stream(response, start, allow_limit=True)


def workload(port, key, notes, order):
    requests = []
    for item in notes:
        messages = [
            dict(role="system", content=SYSTEM),
            dict(role="user", content=item["text"]),
        ]
        prompt = post(
            port,
            key,
            "/apply-template",
            dict(messages=messages, add_generation_prompt=True),
        )
        if (
            item["text"] not in prompt
            or SYSTEM not in prompt
            or "assistant" not in prompt
        ):
            raise ValueError("Incomplete rendered chat template")
        requests.append(dict(serving.request(item["text"]), prompt=prompt))

    def send(i):
        result = post(port, key, "/completion", requests[i])
        answer = result.pop("answer")
        return dict(
            index=i,
            exact=answer.strip() == notes[i]["code"],
            answer_sha256=answer_digest(answer),
            **result,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(send, order[:2]))
        start = time.perf_counter()
        rows = list(pool.map(send, order))
        return dict(seconds=time.perf_counter() - start, rows=rows)


def verify(log, s, host, layers, default):
    mode = "enabled" if s.flash == "on" else "disabled"
    normalized = re.sub(r"[ \t]+", " ", log)
    for token in (
        f"using device CUDA0 ({host['gpu']})",
        f"offloaded {s.layers}/{layers} layers to GPU",
        f"n_threads = {s.threads} ",
        "n_slots = 2, n_ctx_slot = 2048",
        "Flash Attention enabled" if default else f"flash_attn = {mode}",
        f"n_batch = {s.batch}\n",
        f"n_ubatch = {s.ubatch}\n",
    ):
        if token not in normalized:
            raise ValueError(f"Missing effective option {token}")


def schedule(data):
    ids = sorted(
        {-1} | {r["picks"][-1] for r in data["live"] if r["picks"][-1] is not None}
    )
    for seed in PLAN["server_blocks"]:
        rng = random.Random(seed)
        order = rng.sample(range(12), 12)
        for p in rng.sample(ids, len(ids)):
            yield seed, p, order


def answer_digest(answer):
    return hashlib.sha256(answer.strip().encode("utf-8")).hexdigest()


def check_answer(row, code, legacy):
    if legacy:
        if "stop_type" in row or "answer_sha256" in row:
            raise ValueError("Mixed server formats")
        return
    fingerprint = row.get("answer_sha256")
    stop = row.get("stop_type")
    if (
        not isinstance(fingerprint, str)
        or not re.fullmatch("[0-9a-f]{64}", fingerprint)
        or (fingerprint == answer_digest(code)) != row["exact"]
        or stop not in ("eos", "word", "limit")
        or (stop == "limit" and row["generated"] != serving.LIMIT)
    ):
        raise ValueError("Invalid answer digest or stop reason")


def design(*, legacy=False):
    data = dict(
        corpus=text_digest(CORPUS),
        flags=serving.flags(),
        system=SYSTEM,
        clients=2,
        request=dict(serving.request(""), prompt="model template"),
    )
    if not legacy:
        data["response"] = "sha256-stripped-utf8-stop-v2"
    return data


def collect(session):
    root = session.root
    notes = corpus()
    data = json.loads((root / "verified.json").read_bytes())
    if data["machine"] != session.host or data["plan"] != text_digest(
        ROOT / "protocol.json"
    ):
        raise ValueError("Changed session before server checks")
    data["server_design"] = locked(root / "server-design.json", design())
    data["server"] = []
    for seed, p, order in schedule(data):
        if time.monotonic() - session.started > PLAN["wall_limit_s"]:
            raise TimeoutError("Server time exhausted")
        setting = None if p == -1 else session.configs[p]
        folder = root / f"server-{seed}-{p}"
        folder.mkdir(exist_ok=True)
        request = dict(
            seed=seed, id=p, order=order, options=setting.options() if setting else []
        )
        locked(folder / "started.json", request)
        dest = folder / "result.json"
        log = folder / "server.log"
        if not dest.exists():
            baseline = session.used()
            peaks = measure.Peaks(session.used)
            start = time.perf_counter()
            with serving.server(session.args, log, setting, peaks) as (port, key):
                values = workload(port, key, notes, order)
            if not environment.wait_release(session.used, baseline):
                raise RuntimeError("Server memory not released")
            measure.save(
                dest,
                dict(
                    id=p,
                    block=seed,
                    ram=peaks.ram,
                    vram=peaks.vram,
                    cost_s=time.perf_counter() - start,
                    **values,
                ),
            )
        r = json.loads(dest.read_bytes())
        verify(
            log.read_text(encoding="utf-8", errors="replace"),
            session.configs[p],
            session.host,
            PLAN["models"][session.name]["layers"],
            p == -1,
        )
        if (r["id"], r["block"], [t["index"] for t in r["rows"]]) != (p, seed, order):
            raise ValueError("Unexpected server order")
        print(session.name, seed, p, sum(t["exact"] for t in r["rows"]), flush=True)
        data["server"].append(r)
    measure.save(root / "result.json", data)


if __name__ == "__main__":
    args = inputs()
    with measure.device() as used:
        for name in args.names:
            collect(Session(args, name, used))
