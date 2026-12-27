"""Offline checks for parallel request traces and frozen stage identities."""

import json
from math import ceil, isfinite
from pathlib import Path

from .. import protocol, serving
from . import scenario as s

DATA = Path(__file__).with_name("data")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value):
    return type(value) in (float, int) and isfinite(value) and value >= 0


NS_PER_MS = 1_000_000


def ticks(ms):
    """Recover integer perf_counter_ns units from the millisecond archive."""
    return round(ms * NS_PER_MS)


def p95(values):
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def wave_stats(wave, items):
    """Failed requests count against quality, never as low latencies."""
    require(number(wave["ms"]) and wave["ms"] > 0, "Invalid wave duration")
    valid, correct = [], 0
    free = [0] * s.CLIENTS
    require(len(wave["rows"]) == len(items), "Incomplete request trace")
    for i, (r, item) in enumerate(zip(wave["rows"], items)):
        client = i % s.CLIENTS
        require(
            r["index"] == i
            and number(r["queued"])
            and number(r["sent"])
            and number(r["end"])
            and free[client] == r["queued"] <= r["sent"] <= r["end"] <= wave["ms"],
            "Invalid client clock",
        )
        free[client] = r["end"]
        if "error" in r:
            require(
                r["error"] in ("timeout", "stream", "http", "transport")
                and "answer" not in r,
                "Invalid failure",
            )
            continue
        serving.check_tokens(r["prompt"], r["generated"])
        require(
            number(r["first"]) and r["sent"] <= r["first"] <= r["end"],
            "Invalid first content time",
        )
        if r["answer"] == item["answer"]:
            correct += 1
            valid.append(r)
    complete = correct == len(items)

    def tail(field):
        return p95([r[field] - r["queued"] for r in valid]) if complete else None

    return dict(
        correct=correct,
        answered=sum("error" not in r for r in wave["rows"]),
        unobserved=0,
        first=tail("first"),
        end=tail("end"),
        rate=1000 * correct / wave["ms"],
        queue=p95([r["sent"] - r["queued"] for r in wave["rows"]]),
    )


def stats(run):
    key = run["key"]
    require(
        type(key["point"]) is int and 0 <= key["point"] < len(s.POINTS), "Invalid point"
    )
    items = s.documents(key["stage"], key["block"])
    require(key["inputs"] == s.digest(items), "Changed inputs")
    wall = run["wall"]
    require(number(wall) and wall > 0 and number(run["journal"]), "Invalid charge")
    if run["status"] != "ok":
        require(
            run["status"] in ("server", "timeout", "memory", "settings", "release"),
            "Unknown status",
        )
        # A telemetry failure can arrive after a complete, measurable wave.
        if "wave" in run:
            return dict(wave_stats(run["wave"], items), ok=False)
        return dict(
            ok=False,
            rate=None,
            correct=None,
            answered=0,
            unobserved=len(items),
            first=None,
            end=None,
            queue=None,
        )
    warm = wave_stats(run["warm"], s.documents("warm"))
    result = wave_stats(run["wave"], items)
    require(
        all(number(run[k]) for k in ("cold", "stop"))
        and abs(
            wall - sum((run["cold"], run["warm"]["ms"], run["wave"]["ms"], run["stop"]))
        )
        < 0.01,
        "Inconsistent process clock",
    )
    require(
        type(run["samples"]) is int
        and run["samples"] >= 2
        and all(number(run[k]) and run[k] > 0 for k in ("ram", "vram")),
        "Invalid memory samples",
    )
    result["ok"] = (
        warm["correct"] == s.CLIENTS
        and result["correct"] == s.SIZE
        and result["first"] <= s.TTFT_MS
        and result["end"] <= s.END_MS
        and run["ram"] <= s.RAM_MIB
        and run["vram"] <= s.VRAM_MIB
    )
    return result


def read(directory, stage, parent=None):
    raw = json.loads((Path(directory) / (stage + ".json")).read_text(encoding="utf-8"))
    data = raw["data"]
    require(
        s.digest(data) == raw["digest"] and data["stage"] == stage,
        "Invalid stage digest",
    )
    require(
        data["parent"] == (s.digest(parent) if parent else None), "Wrong predecessor"
    )
    require(
        number(data["setup"])
        and number(data["elapsed"])
        and data["setup"] <= data["elapsed"] <= 1000 * s.LIMITS[stage],
        "Invalid stage duration",
    )
    host = data["host"]
    require(host["weights"] == protocol.MODEL_SHA256, "Changed model weights")
    require(host["protocol"] == s.digest(s.design(host["threads"])), "Changed protocol")
    if parent:
        require(
            host == parent["host"] and data["session"] == parent["session"],
            "Mixed series",
        )
    for r in data["runs"]:
        require(r["key"]["stage"] == stage, "Mixed workloads")
        stats(r)
    return data
