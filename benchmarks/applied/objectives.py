"""Training-only cross-validation and a disjoint pilot transfer check."""

import json
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np
from sklearn.datasets import load_diabetes, load_digits
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR


@dataclass(frozen=True)
class Training:
    x: np.ndarray
    y: np.ndarray
    folds: tuple


def _partition(train, valid, size):
    if (
        not len(train)
        or not len(valid)
        or not np.array_equal(np.sort(np.concatenate([train, valid])), np.arange(size))
    ):
        raise ValueError("Invalid partition")


def _training(x, y, ids, classifier, seed):
    splitter = StratifiedKFold if classifier else KFold
    folds = tuple(splitter(3, shuffle=True, random_state=seed).split(x[ids], y[ids]))
    for train, valid in folds:
        _partition(train, valid, len(ids))
    validations = np.concatenate([v for _, v in folds])
    if not np.array_equal(np.sort(validations), np.arange(len(ids))):
        raise ValueError("Incomplete validation coverage")
    return Training(x[ids], y[ids], folds)


def prepare(task, *, expected=None):
    """Return no final-test data. Store row IDs in original dataset coordinates."""
    classifier = task.name == "digits"
    if classifier:
        x, y = load_digits(return_X_y=True)
    else:
        x, y = load_diabetes(return_X_y=True, scaled=False)

    def split(ids, seed):
        return train_test_split(
            ids,
            test_size=0.2,
            random_state=seed,
            stratify=y[ids] if classifier else None,
        )

    dev, blind = split(np.arange(len(y)), task.seed)
    _partition(dev, blind, len(y))
    pilot, check = split(dev, task.seed + 1)
    if not np.array_equal(np.sort(np.r_[pilot, check]), np.sort(dev)):
        raise ValueError("Invalid pilot split")
    train = _training(x, y, pilot, classifier, task.seed + 2)
    full = _training(x, y, dev, classifier, task.seed + 3)

    def describe(data, ids):
        return {
            "rows": ids.tolist(),
            "validation": [ids[v].tolist() for _, v in data.folds],
        }

    manifest = dict(
        dataset=task.name,
        source="sklearn.datasets.load_digits"
        if classifier
        else "sklearn.datasets.load_diabetes(scaled=False)",
        arrays=[
            dict(
                shape=list(a.shape),
                dtype=a.dtype.str,
                sha256=sha256(a.tobytes()).hexdigest(),
            )
            for a in (x, y)
        ],
        development=describe(full, dev),
        pilot=describe(train, pilot),
        check=check.tolist(),
        reserved=blind.tolist(),
    )
    if expected is not None and manifest != expected:
        raise ValueError("Dataset or split mismatch")
    return train, (x[check], y[check]), full, manifest


def loss(task, total, n):
    return total / n if task.name == "digits" else (total / n) ** 0.5


def fit(task, params, x, y, xv, yv, deadline, progress=None):
    if perf_counter() >= deadline:
        raise TimeoutError("Pilot fit deadline")
    cls = SVC if task.name == "digits" else SVR
    model = make_pipeline(StandardScaler(), cls(**params))
    row = dict(n=len(yv), train=len(y), error=None, total=None, loss=None)
    if progress:
        progress("fit_start", dict(n=len(yv), train=len(y)))
    start = perf_counter()
    try:
        model.fit(x, y)
        predictions = model.predict(xv)
        if predictions.shape != yv.shape or not np.isfinite(predictions).all():
            raise ValueError("Invalid predictions")
        if cls is SVC:
            total = int(np.count_nonzero(predictions != yv))
        else:
            total = float(np.sum((predictions - yv) ** 2))
        if not np.isfinite(total):
            raise ValueError("Invalid loss")
        row.update(total=total, loss=loss(task, total, len(yv)))
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        row["error"] = type(exc).__name__ + ": " + str(exc)
    row["seconds"] = perf_counter() - start
    if progress:
        progress("fit_end", row)
    return row


def evaluate(task, data, params, deadline=float("inf"), progress=None):
    folds = []
    for train, valid in data.folds:
        row = fit(
            task,
            params,
            data.x[train],
            data.y[train],
            data.x[valid],
            data.y[valid],
            deadline,
            progress,
        )
        folds.append(row)
        if row["error"]:
            return dict(params=params, folds=folds, score=None)
    score = loss(task, sum(r["total"] for r in folds), len(data.y))
    return dict(params=params, folds=folds, score=score)


def refit(task, data, params, check, deadline=float("inf"), progress=None):
    return fit(task, params, data.x, data.y, *check, deadline, progress)


def partition_id(*arrays):
    digest = sha256()
    for array in arrays:
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def choice(task, method, seed, call_id, params, train, check):
    return dict(
        task=task.name,
        method=method,
        seed=seed,
        call_id=call_id,
        params=dict(params),
        train_id=partition_id(train.x, train.y),
        check_id=partition_id(*check),
    )


def receipt_id(row):
    encoded = json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(encoded.encode()).hexdigest()


def transfer(task, train, check, frozen, deadline=float("inf"), progress=None):
    """Keep the fitted inputs and the observed outcome together at the producer."""
    inputs = choice(
        task,
        frozen["method"],
        frozen["seed"],
        frozen["call_id"],
        frozen["params"],
        train,
        check,
    )
    if inputs != frozen:
        raise ValueError("Mismatched refit inputs")
    result = refit(task, train, inputs["params"], check, deadline, progress)
    row = dict(**inputs, **result)
    return dict(**row, receipt=receipt_id(row))
