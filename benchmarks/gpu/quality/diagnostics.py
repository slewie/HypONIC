"""Numerical gate and separate instrumentation passes for both panels."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import protocol as p
from . import workload as w
from .engine import Engine, activity


def tape(tied, seed=42):
    rng = np.random.default_rng(seed)
    shape = (w.POP, w.DIM)
    x = rng.uniform(-1, 1, shape)
    v = rng.uniform(-2, 2, shape)
    if tied:
        x[:] = np.linspace(-0.75, 0.75, w.POP)[:, None]
        v.fill(0)
    return [x, v, *(rng.uniform(0, 1, 2) for _ in range((w.BUDGET - 1) // w.POP))]


def parity(engine, data, case, seed=42):
    runs = []
    for impl in (Engine("numpy"), engine):
        states = []
        impl.run(
            data,
            0,
            tape=tape(case == "ties", seed),
            capture=states,
            control=case == "sphere",
        )
        runs.append(states)
    if len(runs[0]) != 21 or len(runs[0][-1]["values"]) != 37:
        raise ValueError("Missing tail")
    errors = {}
    for left, right in zip(*runs, strict=True):
        if left.keys() != right.keys():
            raise ValueError("Missing records")
        for field, x in left.items():
            y = right[field]
            tol = (
                0
                if case != "sphere"
                and field in ("values", "p_best", "g_best", "failures")
                else p.ATOL
            )
            if (
                x.shape != y.shape
                or not np.isfinite(x).all()
                or not np.allclose(x, y, rtol=0, atol=tol)
            ):
                raise ValueError(f"{case} diverged at {field}")
            errors[field] = max(errors.get(field, 0), float(np.max(np.abs(x - y))))
        if case == "ties":
            np.testing.assert_array_equal(right["p_best_coords"], runs[1][0]["coords"])
            np.testing.assert_array_equal(
                right["g_best_coords"], runs[1][0]["coords"][0]
            )
    return errors


def check_refresh(engine, data, seed=730):
    """Change one more label each time, retaining tensor shapes and layout."""
    pred, correct = data
    indices = np.flatnonzero(correct[:, 0])[:7]
    if len(indices) != 7:
        raise ValueError("Need seven correct baseline predictions")
    bases = []
    for count in range(8):
        changed = correct.copy()
        changed[indices[:count], 0] = 0
        panel = pred, changed
        bases.append(w.inputs(panel)[2])
        result = engine.measure(panel, seed, "trace")
        if result["compiler_ms"]:
            raise ValueError("Changed inputs caused recompilation")
    return bases


def environment():
    from ..environment import manifest

    setup = manifest()
    setup.pop("packages")
    setup["numpy"] = np.__version__
    return json.loads(json.dumps(setup))


def collect():
    setup = environment()
    results = {}
    for size in w.SIZES:
        data = w.load(w.CACHE, size)
        if w.identity(data) != p.VALIDATION[size]:
            raise ValueError("Changed validation panel")
        with threadpool_limits(limits=p.THREADS[size], user_api="blas"):
            for method in p.BACKENDS:
                print(size, method, flush=True)
                engine = Engine(method)
                checks = {
                    case: parity(engine, data, case)
                    for case in ("routing", "ties", "sphere")
                }
                # Take the worst routing error across three shared trajectories.
                for seed in (43, 44):
                    extra = parity(engine, data, "routing", seed)
                    checks["routing"] = {
                        key: max(value, extra[key])
                        for key, value in checks["routing"].items()
                    }
                # Warm the regular path, distinct from the numerical tape.
                engine.measure(data, 701, "plain")
                passes = []
                for seed in range(711, 714):
                    order = ("plain", "trace", "events")
                    shift = seed % 3
                    measured = {
                        mode: engine.measure(data, seed, mode)
                        for mode in order[shift:] + order[:shift]
                    }
                    plain = measured["plain"]
                    for item in measured.values():
                        if (
                            item["compiler_ms"]
                            or item["loss"] != plain["loss"]
                            or item["position"] != plain["position"]
                        ):
                            raise ValueError(
                                "Instrumentation changed search or recompiled"
                            )
                    row = dict(
                        seed=seed,
                        loss=plain["loss"],
                        times={k: v["ms"] for k, v in measured.items()},
                        intervals=measured["events"]["intervals"],
                    )
                    if method == "numpy":
                        row["peak"] = engine.memory(data, seed)
                    else:
                        row["peak"] = max(v["peak"] for v in measured.values())
                        row["activity"] = activity(engine, data, seed, plain)
                    passes.append(row)
                results[f"{size}-{method}"] = dict(errors=checks, passes=passes)
                if method == "compiled":
                    results[f"{size}-{method}"]["refresh_bases"] = check_refresh(
                        engine, data
                    )
    return dict(series=p.REPEAT, host=setup, inputs=p.VALIDATION, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = collect()
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, indent=2)
        file.write("\n")
