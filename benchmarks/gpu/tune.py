"""Search one immutable product. Log each unique evaluation before aggregating."""

from dataclasses import asdict
from pathlib import Path
from random import Random
from time import perf_counter

import optuna

from hyponic import Study

from .monitor import device_state, observe
from .protocol import BUDGET, METHODS, SEEDS, SHARED_BYTES, SOURCES, Tile, grid, space
from .provenance import store_series


def allowed(scale):
    return [t for t in grid(scale) if t.shared_bytes <= SHARED_BYTES]


def search(method, scale, seed, evaluate, *, initial=(), repair=True, width=1):
    """The hardware experiment uses defaults. Paired replay can override them."""
    axes = space(scale)
    budget = BUDGET[scale]
    if method in ("random", "iwpso"):
        study = Study(
            axes,
            method=method,
            unique=repair,
            initial=[asdict(t) for t in initial],
            population_size=4,
            seed=seed,
            max_evals=budget,
            forbidden=[asdict(t) for t in grid(scale) if t.shared_bytes > SHARED_BYTES],
            **({"replace": True} if method == "random" and not repair else {}),
        )
        while not study.done:
            for trial in study.ask(4):
                value = evaluate(Tile(**trial.params), trial.source)
                study.tell(
                    trial.id, value, status="failed" if value is None else "completed"
                )
        return study
    if method != "tpe" or width not in (1, 4):
        raise ValueError("Invalid policy")
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=4)
    study = optuna.create_study(sampler=sampler)
    for t in initial:
        study.enqueue_trial(asdict(t))
    remaining = allowed(scale)
    rng = Random(seed)
    failed = optuna.trial.TrialState.FAIL
    valid = False
    for start in range(0, budget, width):
        pending = []
        for i in range(start, min(start + width, budget)):
            trial = study.ask()
            proposal = Tile(
                **{k: trial.suggest_categorical(k, v) for k, v in axes.items()}
            )
            tile = proposal if proposal in remaining else rng.choice(remaining)
            if repair:
                remaining.remove(tile)
            origin = "initial" if i < len(initial) else "optimizer"
            if proposal != tile:
                origin = (
                    "forbidden" if proposal.shared_bytes > SHARED_BYTES else "duplicate"
                )
            pending.append((trial, tile, origin, proposal))
        for trial, tile, origin, proposal in pending:
            value = evaluate(tile, origin)
            valid |= value is not None
            if tile == proposal and value is not None:
                study.tell(trial, value)
            else:
                study.tell(trial, state=failed)
                if value is not None:
                    # Only the actually measured parameters receive a score.
                    study.add_trial(
                        optuna.trial.create_trial(
                            params=asdict(tile),
                            distributions=trial.distributions,
                            value=value,
                        )
                    )
        if start + width == 4 and not valid:
            break
    return study


class _EmptyGrid(Exception):
    """Stop the native tuner before it relaunches an invalid winner."""


def native(op, kernel, tiles, record):
    import triton

    from .kernel import config

    configs = [config(tile) for tile in tiles]
    order = iter(enumerate(tiles, 1))
    valid = False

    def timer(call, quantiles):
        nonlocal valid
        index, tile = next(order)
        value = record(tile, "grid", op.measure(call))
        valid |= value is not None
        if index == len(tiles) and not valid:
            raise _EmptyGrid
        return [float("inf") if value is None else value] * len(quantiles)

    tuner = triton.autotune(configs=configs, key=["M", "N", "K"], do_bench=timer)(
        kernel
    )
    try:
        op.launch(tuner)
    except _EmptyGrid:
        return None
    if list(tuner.configs_timings) != configs:
        raise RuntimeError("Unexpected autotuner order")
    return tiles[configs.index(tuner.best_config)]


def tune(op, kernel, scale, method, seed, mode):
    import torch

    tiles = allowed(scale)
    indices = {tile: i for i, tile in enumerate(grid(scale))}
    trials = []

    total = len(tiles) if method == "autotune" else BUDGET[scale]

    def record(tile, origin, result):
        row = dict(tile=indices[tile], origin=origin, **result)
        observe(op, row, len(trials) + 1, total)
        row["elapsed_ms"] = ms(start)
        trials.append(row)
        return result["us"]

    def evaluate(tile, origin):
        return record(tile, origin, op.evaluate(kernel, tile))

    Random(seed).shuffle(tiles)
    state = device_state()
    torch.cuda.synchronize()
    start = perf_counter()
    if method == "autotune":
        selected = native(op, kernel, tiles, record)
    else:
        search(method, scale, seed, evaluate)
    torch.cuda.synchronize()
    elapsed = ms(start)
    valid = [r for r in trials if r["us"] is not None]
    winner = min(valid, key=lambda r: r["us"])["tile"] if valid else None
    if method == "autotune" and valid and winner != indices[selected]:
        raise RuntimeError("Unexpected native winner")
    reason = (
        None if valid else ("empty_grid" if method == "autotune" else "invalid_start")
    )
    return dict(
        method=method,
        seed=seed,
        mode=mode,
        ms=elapsed,
        winner=winner,
        trials=trials,
        reason=reason,
        device=state,
    )


def ms(start):
    return round((perf_counter() - start) * 1000, 4)


def check_grid(shape, scale, kernel):
    """Remeasure every eligible tile (and torch.mm) with new operands per seed."""
    from .kernel import Product, inputs

    rows = []
    for seed in SEEDS:
        op = Product(*inputs(shape, 1000 + seed))
        indices = [i for i, t in enumerate(grid(scale)) if t in allowed(scale)] + [None]
        Random(1000 + seed).shuffle(indices)
        state = device_state()
        for index, i in enumerate(indices, 1):
            result = op.baseline() if i is None else op.evaluate(kernel, grid(scale)[i])
            row = dict(seed=seed, tile=i, **result)
            if index == 1:
                row["device"] = state
            observe(op, row, index, len(indices))
            rows.append(row)
    return rows


def run(scale):
    from .kernel import Product, inputs, isolated_kernel

    shape = SOURCES[scale]
    op = Product(*inputs(shape, 42))
    data = dict(
        shape=shape,
        grid=[
            dict(
                **asdict(t),
                excluded="shared_memory" if t.shared_bytes > SHARED_BYTES else None,
            )
            for t in grid(scale)
        ],
        runs=[],
    )
    # Warm the runtime and graph machinery without populating a method's cache.
    with isolated_kernel() as prime:
        op.evaluate(prime, allowed(scale)[0])
        if op.baseline()["error"]:
            raise RuntimeError("GPU preflight failed")
    with isolated_kernel() as warm:
        data["preheat"] = [op.evaluate(warm, t) for t in allowed(scale)]
        for seed in SEEDS:
            modes = ["cold", "warm"] if seed % 2 == 0 else ["warm", "cold"]
            for mode in modes:
                offset = seed % len(METHODS)
                for method in METHODS[offset:] + METHODS[:offset]:
                    if mode == "cold":
                        with isolated_kernel() as fresh:
                            result = tune(op, fresh, scale, method, seed, mode)
                    else:
                        result = tune(op, warm, scale, method, seed, mode)
                    data["runs"].append(result)
                print(scale, seed, mode, flush=True)
        data["checks"] = check_grid(shape, scale, warm)
    return data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for scale in SOURCES:
        store_series(args.directory, "source", run(scale), scale)
