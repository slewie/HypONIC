"""
This module contains metrics for evaluating classification models.
"""

from hyponic.metrics.decorators import (
    add_metric_info,
    maximize_metric,
    minimize_metric,
    probability_metric,
)

import numpy as np


@maximize_metric
@add_metric_info("Accuracy is the fraction of predictions model got right.")
def accuracy(y_true, y_pred) -> float:
    actual, predicted = np.asarray(y_true), np.asarray(y_pred)
    if actual.ndim != 1 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("Expected equally sized nonempty label vectors")
    return float(np.mean(actual == predicted))


def _binary_counts(y_true, y_pred, pos_label):
    actual, predicted = np.asarray(y_true), np.asarray(y_pred)
    if actual.ndim != 1 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("Expected equally sized nonempty label vectors")
    for labels in (actual, predicted):
        if labels.dtype.kind == "f" and not np.isfinite(labels).all():
            raise ValueError("Class labels must be finite")
    classes = set(actual.tolist()) | set(predicted.tolist())
    if len(classes) > 2:
        raise ValueError("Binary metrics require at most two classes")
    if len(classes) == 2 and pos_label not in classes:
        raise ValueError("Specify pos_label as one of the two class labels")
    if pos_label not in classes:
        return 0, 0, 0, len(actual)
    positive = actual == pos_label
    selected = predicted == pos_label
    tp = np.count_nonzero(positive & selected)
    fp = np.count_nonzero(selected) - tp
    fn = np.count_nonzero(positive) - tp
    return tp, fp, fn, len(actual) - tp - fp - fn


@maximize_metric
@add_metric_info("Fraction of positive predictions that are correct.")
def precision(y_true, y_pred, *, pos_label=1) -> float:
    tp, fp, _, _ = _binary_counts(y_true, y_pred, pos_label)
    return tp / (tp + fp) if tp + fp else 0.0


@maximize_metric
@add_metric_info("Fraction of actual positives that are detected.")
def recall(y_true, y_pred, *, pos_label=1) -> float:
    tp, _, fn, _ = _binary_counts(y_true, y_pred, pos_label)
    return tp / (tp + fn) if tp + fn else 0.0


@maximize_metric
@add_metric_info("Harmonic mean of precision and recall.")
def f1_score(y_true, y_pred, *, pos_label=1) -> float:
    return fbeta(y_true, y_pred, pos_label=pos_label)


@maximize_metric
@add_metric_info("Weighted harmonic mean of precision and recall.")
def fbeta(y_true, y_pred, beta: float = 1.0, *, pos_label=1) -> float:
    if np.isnan(beta) or beta < 0:
        raise ValueError("beta must be nonnegative")
    tp, fp, fn, _ = _binary_counts(y_true, y_pred, pos_label)
    if not tp:
        return 0.0
    # Invert large weights to avoid overflow and include beta=inf (recall).
    if beta > 1:
        beta, fp, fn = 1 / beta, fn, fp
    numerator = (1 + beta**2) * tp
    return numerator / (numerator + fp + beta**2 * fn)


@add_metric_info("Binary counts in HypONIC order [[TP, FP], [FN, TN]].")
def confusion_matrix(y_true, y_pred, *, pos_label=1) -> np.ndarray:
    tp, fp, fn, tn = _binary_counts(y_true, y_pred, pos_label)
    return np.array([[tp, fp], [fn, tn]])


@minimize_metric
@probability_metric
@add_metric_info("Mean negative log probability assigned to the true class.")
def log_loss(y_true, y_pred, *, labels=None) -> float:
    """Columns follow labels, or sorted unique targets if labels are omitted."""
    y = np.asarray(y_true)
    p = np.asarray(y_pred)
    if y.ndim != 1 or not y.size or p.ndim not in (1, 2) or len(p) != len(y):
        raise ValueError("Expected one probability row per target label")
    if p.dtype.kind != "f":
        p = p.astype(float)
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if p.ndim == 1 or p.shape[1] == 1:
        positive = p.reshape(-1)
        p = np.column_stack((1 - positive, positive))
    if not np.allclose(p.sum(axis=1), 1, rtol=1e-6):
        raise ValueError("Probability rows must sum to one")

    classes = np.unique(y) if labels is None else np.asarray(labels)
    if labels is None and len(classes) == 1 and classes[0] in (0, 1):
        classes = np.array([0, 1])
    if (
        classes.ndim != 1
        or len(classes) < 2
        or len(classes) != p.shape[1]
        or len(np.unique(classes)) != len(classes)
    ):
        raise ValueError("Provide one distinct class label per probability column")
    indices = {label: i for i, label in enumerate(classes)}
    try:
        columns = [indices[label] for label in y]
    except KeyError as exc:
        raise ValueError(f"Unknown target class {exc.args[0]!r}") from exc
    eps = np.finfo(p.dtype).eps
    correct = p[np.arange(len(y)), columns]
    return float(-np.log(np.clip(correct, eps, 1 - eps)).mean(dtype=float))


@minimize_metric
@probability_metric
@add_metric_info("Binary log loss for positive-class probabilities or two columns.")
def binary_crossentropy(y_true, y_pred, *, labels=None) -> float:
    p = np.asarray(y_pred)
    if p.ndim == 2 and p.shape[1] > 2:
        raise ValueError("Binary cross-entropy requires two classes")
    return log_loss(y_true, p, labels=labels)


@minimize_metric
@probability_metric
@add_metric_info("Log loss for class labels or one-hot targets.")
def categorical_crossentropy(y_true, y_pred, *, labels=None) -> float:
    y = np.asarray(y_true)
    if y.ndim == 2:
        if (
            y.shape != np.shape(y_pred)
            or not np.isin(y, [0, 1]).all()
            or not np.all(y.sum(axis=1) == 1)
        ):
            raise ValueError("Expected one-hot targets matching the probability matrix")
        labels = np.arange(y.shape[1])
        y = y.argmax(axis=1)
    return log_loss(y, y_pred, labels=labels)
