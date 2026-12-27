"""One timed session in a new interpreter with empty compiler caches."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from ..monitor import device_state
from . import protocol as p
from . import workload as w
from .diagnostics import environment
from .engine import Engine
from .evidence import digest, gate, read, require, validate_pairs


def paired_runs(size, session, engines, data):
    pairs = []
    for seed, order in p.pairs(size, session):
        runs = []
        for method in order:
            row = engines[method].measure(data, seed, "trace")
            require(not row["compiler_ms"], "Recompiled during matched run")
            runs.append(dict(method=method, trace=row["trace"], peak=row["peak"]))
        pairs.append(dict(seed=seed, runs=runs))
    return pairs


def collect(size, session, diagnostics):
    gate(diagnostics)
    require(diagnostics.get("series") == p.REPEAT, "Use fresh diagnostics")
    data = w.load(w.CACHE, size)
    require(w.identity(data) == p.VALIDATION[size], "Unexpected panel")
    import torch

    require(torch.cuda.device_count() == 1, "Expose one GPU")
    require(environment() == diagnostics["host"], "Diagnostics on a different host")
    engines = {key: Engine(key) for key in p.BACKENDS}
    with threadpool_limits(limits=p.THREADS[size], user_api="blas"):
        # Initialize libraries and context. Leave all search operators cold.
        a = np.ones((32, 32))
        b = torch.as_tensor(a, device="cuda")
        require(np.array_equal(a @ a, (b @ b).cpu().numpy()), "Matmul setup failed")
        pools = [
            q
            for q in threadpool_info()
            if q["user_api"] == "blas" and q["prefix"].endswith("openblas")
        ]
        require(
            pools and pools[0]["num_threads"] == p.THREADS[size],
            "Unexpected NumPy thread limit",
        )
        before = device_state()
        rows = []
        for block, method, seed in p.schedule(size, session, repeat=True):
            row = engines[method].measure(data, seed, "trace")
            require(
                bool(row["compiler_ms"]) == (method == "compiled" and block == 0),
                "Unexpected compilation",
            )
            rows.append(dict(block=block, method=method, seed=seed, **row))
        after = device_state()
        for row in rows:
            if row["method"] == "numpy":
                row["peak"] = engines["numpy"].memory(data, row["seed"])
        pairs = paired_runs(size, session, engines, data)
    result = dict(
        series=p.REPEAT,
        pairs=pairs,
        size=size,
        session=session,
        diagnostics=digest(diagnostics),
        target=p.TARGET[size],
        horizon=p.HORIZON,
        threads=p.THREADS[size],
        blas=pools[0]["version"],
        before=before,
        after=after,
        rows=rows,
    )
    validate_pairs(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=w.SIZES)
    parser.add_argument("session", type=int, choices=p.SESSIONS)
    parser.add_argument("--out", type=Path, default=w.CACHE / "repeat")
    args = parser.parse_args()
    output = args.out / f"{args.size}-{args.session}.json"
    with (
        output.open("x", encoding="utf-8") as file,
        tempfile.TemporaryDirectory() as cache,
    ):
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(Path(cache) / "inductor")
        os.environ["TRITON_CACHE_DIR"] = str(Path(cache) / "triton")
        try:
            result = collect(args.size, args.session, read(args.out / "profile.json"))
        except Exception as error:
            json.dump(dict(failure=type(error).__name__, reason=str(error)), file)
            raise
        json.dump(result, file, allow_nan=False)
    print(output, len(result["rows"]), "runs", flush=True)


if __name__ == "__main__":
    main()
