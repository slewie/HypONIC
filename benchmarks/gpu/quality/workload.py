"""Fit once on RouterBench train. Only the scoring step opens test outcomes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ..population import optimize

SIZES = {"arc": 306, "pool": 4915}
TEST = {"arc": 314, "pool": 4887}
DIM = 16
POP = 256
BUDGET = 20 * POP + 37
STEP = 2 * POP
PILOT = tuple(range(101, 109))
SOURCE = Path("build/routerbench")
CACHE = Path("build/gpu-quality")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def prepare(source, cache, split="validation", *, validation_cache=None):
    from ...routerbench import data, policy

    if json.loads((source / "manifest.json").read_bytes()) != json.loads(
        data.REFERENCE.read_bytes()
    ):
        raise ValueError("Unexpected RouterBench split")
    train = data.read_table(source, "train", "inputs")
    outcomes = data.read_outcomes(source, "train", train)
    router = policy.Router([x[-1] for x in train], outcomes)
    if split == "test":
        validation = data.read_table(source, "validation", "inputs")
        repeated = router.predict_grid([x[-1] for x in validation])
        original = load(validation_cache or cache, "pool")[0]
        if not np.array_equal(
            np.stack([repeated[k] for k in sorted(repeated)]), original
        ):
            raise ValueError("Refitted models differ from the validation models")
    rows = data.read_table(source, split, "inputs")
    if split == "test" and {r[2] for r in validation}.intersection(r[2] for r in rows):
        raise ValueError("Overlapping validation stems")
    labels = data.read_outcomes(source, split, rows).correct
    if {r[2] for r in train}.intersection(r[2] for r in rows):
        raise ValueError("Overlapping train stems")
    estimates = router.predict_grid([x[-1] for x in rows])
    matrix = np.stack([estimates[k] for k in sorted(estimates)])
    cache.mkdir(parents=True, exist_ok=True)
    for size, n in (SIZES if split == "validation" else TEST).items():
        keep = [
            i
            for i, row in enumerate(rows)
            if size == "pool" or row[1] == "arc-challenge"
        ]
        if len(keep) != n:
            raise ValueError("Unexpected size")
        path = cache / f"{split}-{size}.npz"
        with path.open("xb") as f:
            np.savez(f, pred=matrix[:, keep], correct=labels[keep])
        print(split, size, identity(load(cache, size, split)), flush=True)


def load(cache, size, split="validation"):
    n = (SIZES if split == "validation" else TEST)[size]
    with np.load(cache / f"{split}-{size}.npz", allow_pickle=False) as f:
        pred, correct = f["pred"], f["correct"]
    if (
        pred.shape != (DIM, n)
        or pred.dtype != np.float64
        or not np.isfinite(pred).all()
    ):
        raise ValueError("Bad predictions")
    if correct.shape != (n, 2) or not np.isin(correct, [0, 1]).all():
        raise ValueError("Bad outcomes")
    return np.ascontiguousarray(pred), np.ascontiguousarray(correct, dtype=np.int8)


def identity(data):
    return digest(b"".join(x.tobytes() for x in data))


def inputs(data):
    pred, correct = data
    # Loss units: 20 per error, 3 per escalation. Constant for the cheap-only policy.
    gain = correct[:, 1] - correct[:, 0]
    return pred - 0.15, 3.0 - 20.0 * gain, int(20 * (len(gain) - correct[:, 0].sum()))


def loss(x, centered, delta, base, xp):
    weights = x + 1.0
    weights = xp.where(weights.sum(1)[:, None] > 0, weights, 1.0)
    # Thresholding is invariant to normalization by the positive weight sum.
    switch = weights @ centered >= 0
    return (switch * delta).sum(1) + base


def check(position, data):
    """Independent host calculation using normalized predictions."""
    pred, correct = data
    w = np.asarray(position, dtype=np.float64) + 1
    if w.shape != (DIM,) or not np.isfinite(w).all() or w.min() < 0 or w.max() > 2:
        raise ValueError("Invalid position")
    if w.sum() == 0:
        w = np.ones_like(w)
    gain = (w / w.sum()) @ pred
    switch = gain >= 0.15
    # Normalizing can round exact threshold ties down by one ulp.
    close = np.abs(gain - 0.15) <= 1e-14
    if close.any():
        switch[close] = w @ (pred[:, close] - 0.15) >= 0
    hits = np.where(switch, correct[:, 1], correct[:, 0]).sum()
    return dict(
        loss=int(20 * (len(switch) - hits) + 3 * switch.sum()),
        hits=int(hits),
        strong=int(switch.sum()),
    )


def cpu_loss(x, centered, delta, base, scratch):
    """Reuse the population workspace. Each output row is a weighted error count."""
    weights = x + 1.0
    weights[~weights.any(axis=1)] = 1
    work = scratch[: len(x)]
    np.matmul(weights, centered, out=work)
    np.greater_equal(work, 0, out=work)
    return work @ delta + base


def pilot(data):
    arrays = inputs(data)

    def score(x):
        return loss(x, *arrays, np)

    rows = []
    for seed in PILOT:
        path = []
        result = optimize(
            (POP, DIM),
            BUDGET,
            seed,
            score,
            observe=lambda count, state: path.append(int(state.g_best)),
        )
        assert check(result.position, data)["loss"] == result.score
        rows.append(path)
    return dict(
        inputs=identity(data),
        paths=rows,
        uniform=int(score(np.zeros((1, DIM)))[0]),
        single=score(2 * np.eye(DIM) - 1).astype(int).tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "pilot"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(SOURCE, CACHE)
    else:
        print(json.dumps({k: pilot(load(CACHE, k)) for k in SIZES}, indent=2))
