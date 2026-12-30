"""Cross-check archived scores from raw data with explicit training rows."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .forecast import DAYS, GRID, PANELS, START, groups, read
from .replay import POLICIES, thaw
from .report import DATA


def block(load, t):
    days = START + DAYS * t + np.arange(DAYS)
    avg = np.stack([load[:, d - 28 : d].mean(axis=(1, 2)) for d in days], axis=1)
    scale = np.maximum(1, avg)[:, :, None]
    lags = np.stack([load[:, days - lag] for lag in (7, 14, 21, 28, 1, 2)], axis=-1)
    base = lags[:, :, :, :4].mean(axis=-1)
    features = np.concatenate(
        (np.broadcast_to(scale[..., None], base.shape + (1,)), lags), axis=-1
    )
    return features, load[:, days], base, scale


def score(train, fit_ids, valid, test_ids, settings):
    raw, y, base, scale = train
    x = (raw[fit_ids] / scale[fit_ids, ..., None]).reshape(-1, 7)
    residual = ((y[fit_ids] - base[fit_ids]) / scale[fit_ids]).ravel()
    xx = x.T @ x
    xy = x.T @ residual
    coefs = np.zeros((7, len(settings)))
    for j, i in enumerate(settings):
        k, penalty = GRID[i]
        if k:
            coefs[:k, j] = np.linalg.solve(
                xx[:k, :k] + len(x) * penalty * np.eye(k), xy[:k]
            )
    raw, y, base, _ = valid
    pred = np.maximum(0, base[test_ids, ..., None] + raw[test_ids] @ coefs)
    return np.abs(pred - y[test_ids, ..., None]).mean(axis=(1, 2))


def verify(load, directory):
    result = json.loads((directory / "transfer.json").read_text(encoding="utf-8"))
    plan = thaw(directory / "choices.json.gz", result["digest"])
    for p, ids in enumerate(PANELS):
        data = {t: block(load[ids[:15]], t) for t in range(-4, 3)}
        for j, t in enumerate([-2, 0, 1, 2, 3]):
            row = plan[5 * p + j]
            ref = np.empty((5, 15, len(GRID)))
            for r, folds in enumerate(groups(p, t)):
                for held in folds:
                    train = sorted(set(range(15)) - set(held))
                    ref[r, held] = score(
                        data[t - 2], train, data[t - 1], held, range(len(GRID))
                    )
            np.testing.assert_allclose(ref, row["oof"], rtol=1e-8, atol=1e-8)
            cv = ref.mean(axis=(0, 1))
            i = int(cv.argmin())
            if t < 0:
                keep = margin = current = i
                expected = [i] * 5
            else:
                grouped = int(ref[0].mean(axis=0).argmin())
                if cv[i] <= 0.99 * cv[margin]:
                    margin = i
                delta = ref[:, :, current] - ref[:, :, i]
                if (
                    cv[i] <= 0.99 * cv[current]
                    and (delta.mean(0) > 0).sum() >= 10
                    and (delta.mean(1) > 0).sum() >= 4
                ):
                    current = i
                expected = [keep, grouped, i, margin, current]
                outcome = result["outcomes"][4 * p + t]
                valid = block(load[ids[15:]], t)
                mae = score(
                    data[t - 1], range(15), valid, slice(None), sorted({0, *expected})
                )
                np.testing.assert_allclose(mae, outcome["mae"], rtol=1e-8, atol=1e-8)
            np.testing.assert_equal(dict(zip(POLICIES, expected)), row["actions"])
    print("Verified CV, choices and transfer on all portfolios.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path, nargs="?", default=DATA)
    args = parser.parse_args()
    with threadpool_limits(1):
        verify(read(args.archive), args.directory)
