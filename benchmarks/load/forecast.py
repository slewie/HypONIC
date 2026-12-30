"""Fixed calendar, clients, and causal day-ahead forecast grid."""

from datetime import date
from hashlib import sha256
from zipfile import ZipFile

import numpy as np

from benchmarks.har.model import require

ZIP_HASH = "f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1"
LAGS = (7, 14, 21, 28, 1, 2)
GRID = [(0, 0)] + [
    (width, penalty)
    for width in (5, 6, 7)
    for penalty in (0.0001, 0.001, 0.01, 0.1, 1, 10)
]
START = (date(2014, 1, 1) - date(2011, 1, 1)).days
DAYS = 91
PANELS = np.array_split(np.random.default_rng(32101).permutation(370), 17)


def read(path):
    import pandas as pd

    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
    require(digest.hexdigest() == ZIP_HASH, "Wrong UCI archive")
    dates = pd.date_range("2011-01-01 00:15", periods=140256, freq="15min")
    columns = [f"MT_{n:03}" for n in range(1, 371)]
    hourly = []
    offset = 0
    with ZipFile(path) as archive, archive.open("LD2011_2014.txt") as stream:
        for frame in pd.read_csv(
            stream,
            sep=";",
            decimal=",",
            index_col=0,
            parse_dates=[0],
            chunksize=96 * 30,
        ):
            require(frame.columns.tolist() == columns, "Client IDs")
            require(frame.index.equals(dates[offset : offset + len(frame)]), "Clock")
            offset += len(frame)
            values = frame.to_numpy(dtype=float)
            require(np.isfinite(values).all() and values.min() >= 0, "Invalid kW")
            hourly.append(values.reshape(-1, 24, 4, 370).mean(axis=2))
    require(offset == len(dates), "Missing readings")
    return np.ascontiguousarray(np.concatenate(hourly).transpose(2, 0, 1))


def groups(panel, t):
    parts = []
    seen = set()
    for repeat in range(5):
        rng = np.random.default_rng([32102, panel, t + 2, repeat])
        while True:
            folds = rng.permutation(15).reshape(3, 5)
            keys = set(map(frozenset, folds))
            if not seen.intersection(keys):
                seen.update(keys)
                parts.append(folds)
                break
    return np.array(parts)


def examples(load, t):
    """Client × hour × feature. No observation from forecast day enters x."""
    a = START + DAYS * t
    b = a + DAYS
    require(28 <= a and b <= load.shape[1], "Block outside archive")
    means = load[:, a - 28 : b - 1].mean(axis=2)
    scale = np.maximum(
        1, np.lib.stride_tricks.sliding_window_view(means, 28, axis=1).mean(axis=2)
    )[:, :, None]
    lags = np.stack([load[:, a - i : b - i] for i in LAGS], axis=-1)
    base = lags[..., :4].mean(axis=-1)
    x = np.concatenate([np.ones_like(lags[..., :1]), lags / scale[..., None]], axis=-1)
    y = load[:, a:b]
    n = len(load)
    return (
        x.reshape(n, -1, len(LAGS) + 1),
        ((y - base) / scale).reshape(n, -1),
        np.broadcast_to(scale, y.shape).reshape(n, -1),
        base.reshape(n, -1),
        y.reshape(n, -1),
    )


def stats(data):
    x, y = data[:2]
    return (
        x.transpose(0, 2, 1) @ x / x.shape[1],
        np.einsum("ijk,ij->ik", x, y) / x.shape[1],
    )


def coefficients(moments, train, ids):
    xx, xy = (m[train].mean(axis=0) for m in moments)
    beta = np.zeros((len(LAGS) + 1, len(ids)))
    for column, idx in enumerate(ids):
        k, penalty = GRID[idx]
        if k:
            beta[:k, column] = np.linalg.solve(xx[:k, :k] + penalty * np.eye(k), xy[:k])
    return beta


def errors(data, valid, beta):
    x, _, scale, base, y = data
    pred = np.maximum(
        0, base[valid, :, None] + scale[valid, :, None] * (x[valid] @ beta)
    )
    return np.abs(pred - y[valid, :, None]).mean(axis=1)
