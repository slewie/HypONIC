"""Generate all actions before reading the held-out outcome table."""

import json
from dataclasses import replace
from io import BytesIO
from time import perf_counter

import numpy as np

from benchmarks.compare import single_worker

from . import policy as model
from .compare import load_frozen, train, write_json
from .data import ROOT, digest, read_table
from .policy import Policy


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
    curve = [replace(selected, cut=i) for i in range(len(model.CUTS))]

    def route(p):
        if p.kind == "ridge":
            return estimates[p.vocab, p.alpha] >= model.CUTS[p.cut]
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
    store_choices(directory, frozen, inputs, actions, curve, us)
    print(f"Saved {len(actions)} policies for {len(inputs)} prompts.")


def identity(frozen, inputs, raw):
    def checksum(obj):
        return digest(json.dumps(obj, sort_keys=True, allow_nan=False).encode())

    return dict(
        selection=checksum(frozen),
        question_order=checksum([row[0] for row in inputs]),
        archive=digest(raw),
    )


def validate(rows, n, masks, curve, us):
    count = len(rows)
    if (
        masks.shape != (count, n)
        or curve.shape != (len(model.CUTS), n)
        or masks.dtype != np.bool_
        or curve.dtype != np.bool_
        or us.shape != (count,)
        or not np.isfinite(us).all()
        or (us < 0).any()
    ):
        raise ValueError("Incomplete decision table")
    if not curve[0].all() or curve[-1].any() or (curve[1:] & ~curve[:-1]).any():
        raise ValueError("Invalid threshold sweep")
    for row, mask in zip(rows, masks, strict=True):
        policy = Policy(**row["policy"])
        if policy.kind in ("cheap", "strong") and not np.all(
            mask == (policy.kind == "strong")
        ):
            raise ValueError("Inconsistent fixed endpoint")
        if policy.kind == "ridge" and policy.cut in (0, len(model.CUTS) - 1):
            if not np.all(mask == (policy.cut == 0)):
                raise ValueError("Inconsistent ridge endpoint")
        if row["method"] == "grid" and row["target"] == "quality":
            if not np.array_equal(mask, curve[policy.cut]):
                raise ValueError("Grid selection differs from the threshold sweep")


def store_choices(directory, frozen, inputs, masks, curve, us):
    validate(frozen["rows"], len(inputs), masks, curve, us)
    path = directory / "choices.npz"
    np.savez_compressed(path, actions=masks, curve=curve, us=us)
    write_json(directory / "replay.json", identity(frozen, inputs, path.read_bytes()))


def saved(directory, frozen, inputs):
    raw = (directory / "choices.npz").read_bytes()
    record = json.loads((directory / "replay.json").read_bytes())
    if record != identity(frozen, inputs, raw):
        raise ValueError("Different selection, question order or replay archive")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        masks, curve, us = data["actions"], data["curve"], data["us"]
    validate(frozen["rows"], len(inputs), masks, curve, us)
    return masks, curve, us


if __name__ == "__main__":
    replay()
