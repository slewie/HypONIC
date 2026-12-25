"""Generate all actions before reading the held-out outcome table."""

from dataclasses import replace
from time import perf_counter

import numpy as np

from benchmarks.compare import single_worker

from .compare import load_frozen, train
from .data import ROOT, digest, read_table
from .policy import CUTS, Policy


def timing_batches(prompts):
    """Use every question once in a common order, even for sorted input."""
    order = np.random.default_rng(42).permutation(len(prompts))
    return [
        [prompts[i] for i in order[start : start + 256]]
        for start in range(0, len(order), 256)
    ]


def decisions(router, prompts, rows):
    estimates = router.predict_grid(prompts)
    policies = [Policy(**r["policy"]) for r in rows]
    selected = next(
        p
        for r, p in zip(rows, policies)
        if r["method"] == "grid" and r["target"] == "quality"
    )
    curve = [replace(selected, cut=i) for i in range(len(CUTS))]

    def route(p):
        if p.kind == "ridge":
            return estimates[p.vocab, p.alpha] >= CUTS[p.cut]
        return router.decide(prompts, p, stream=1)

    actions = np.stack([route(p) for p in policies])
    sweep = np.stack([route(p) for p in curve])
    # Time a single policy including text processing, without the validation cache.
    timing = {}
    batches = timing_batches(prompts)
    for policy, mask in zip(policies, actions):
        key = (policy.kind, policy.vocab, policy.alpha)
        if key in timing:
            continue
        # Check the full original stream before timing. A coin flip uses an
        # order-dependent RNG stream, so shuffled batches cannot supply actions.
        direct = router.decide(prompts, policy, stream=1)
        if not np.array_equal(direct, mask):
            raise ValueError("Inconsistent decisions")
        durations = []
        for _ in range(3):
            start = perf_counter()
            for batch in batches:
                router.decide(batch, policy, stream=1)
            durations.append((perf_counter() - start) * 1e6 / len(prompts))
        timing[key] = np.median(durations)
    times = [timing[p.kind, p.vocab, p.alpha] for p in policies]
    return actions, sweep, np.array(times)


def replay(directory=ROOT):
    frozen = load_frozen(directory)
    with single_worker():
        router = train(directory)
        inputs = read_table(directory, "test", "inputs")
        actions, curve, us = decisions(router, [r[3] for r in inputs], frozen["rows"])
    np.savez_compressed(
        directory / "choices.npz",
        actions=actions,
        curve=curve,
        us=us,
        selection=digest((directory / "frozen.json").read_bytes()),
    )
    print(f"Saved {len(actions)} policies for {len(inputs)} prompts.")


def saved(directory, frozen, n):
    with np.load(directory / "choices.npz", allow_pickle=False) as data:
        if data["selection"].item() != digest((directory / "frozen.json").read_bytes()):
            raise ValueError("Replayed a different selection")
        masks, curve, us = data["actions"], data["curve"], data["us"]
        count = len(frozen["rows"])
        if (
            masks.shape != (count, n)
            or curve.shape != (len(CUTS), n)
            or masks.dtype != np.bool_
            or curve.dtype != np.bool_
            or us.shape != (count,)
            or not np.isfinite(us).all()
            or (us < 0).any()
        ):
            raise ValueError("Incomplete decision table")
        return masks, curve, us


if __name__ == "__main__":
    replay()
