"""Serial seed-1000 live searches and shared, independent rechecks."""

import json
import random
import time

from benchmarks.llama_cpp import measure

from . import search
from .transfer import PLAN, ROOT, Session, inputs, locked, observation, text_digest


def finalists(data):
    ids = {-1}
    for path in data["paths"]:
        if (
            path["task"] == "limited"
            and path["seed"] == PLAN["live_seed"]
            and path["unique"]
        ):
            ids.update(path["picks"])
    for run in data["live"]:
        ids.update(run["picks"])
    return sorted(ids - {None})


def live(session):
    root = session.root
    data = json.loads((root / "panels.json").read_bytes())
    if data["machine"] != session.host or data["plan"] != text_digest(
        ROOT / "protocol.json"
    ):
        raise ValueError("Host changed")
    methods = PLAN["methods"]
    seed = PLAN["live_seed"]
    order = random.Random(seed).sample(methods, len(methods))
    live = []
    for method in order:
        dest = root / f"live-{method}.json"
        if not dest.exists():
            records = []
            resumed = any(root.glob(f"live-{method}-*/result.json"))

            def evaluate(p):
                record = session.pg(f"live-{method}-{len(records)}", p)
                records.append(record)
                return observation(record, "limited", data["cap"])

            start = time.perf_counter()
            row = search.walk(
                PLAN["shape"],
                seed,
                method,
                True,
                PLAN["live_calls"],
                PLAN["batch"],
                evaluate,
                constrained=True,
            )
            row["wall_s"] = None if resumed else time.perf_counter() - start
            row["picks"] = [search.best(row, n) for n in PLAN["budgets"]]
            del row["observed"]
            row["records"] = records
            measure.save(dest, row)
        result = json.loads(dest.read_bytes())
        live.append(result)
        print(session.name, method, result["picks"], result["wall_s"], flush=True)
    data["live"] = live
    selected = locked(root / "finalists.json", finalists(data))
    data["fresh"] = []
    for block in PLAN["fresh_blocks"]:
        for p in random.Random(block).sample(selected, len(selected)):
            data["fresh"].append(
                dict(block=block, **session.pg(f"fresh-{block}-{p}", p))
            )
    measure.save(root / "verified.json", data)


if __name__ == "__main__":
    args = inputs()
    with measure.device() as used:
        for name in args.names:
            live(Session(args, name, used))
