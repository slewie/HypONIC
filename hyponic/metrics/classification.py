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
import numba as nb


@maximize_metric
@add_metric_info("Accuracy is the fraction of predictions model got right.")
def accuracy(y_true, y_pred) -> float:
    actual, predicted = np.asarray(y_true), np.asarray(y_pred)
    if actual.ndim != 1 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("Expected equally sized nonempty label vectors")
    return float(np.mean(actual == predicted))


@maximize_metric
@add_metric_info("Precision is the fraction of positive predictions that are correct.")
@nb.njit
def precision(y_true: np.array, y_pred: np.array) -> np.ndarray | float:
    tp = np.sum(np.logical_and(y_true == 1, y_pred == 1))
    fp = np.sum(np.logical_and(y_true == 0, y_pred == 1))
    if tp + fp == 0:
        return 0.0
    return tp / (tp + fp)


@maximize_metric
@add_metric_info("Recall is the fraction of positive predictions that are correct")
@nb.njit
def recall(y_true: np.array, y_pred: np.array) -> np.ndarray | float:
    tp = np.sum(np.logical_and(y_true == 1, y_pred == 1))
    fn = np.sum(np.logical_and(y_true == 1, y_pred == 0))
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)


@maximize_metric
@add_metric_info("F1 score is the harmonic mean of precision and recall.")
@nb.njit
def f1_score(y_true: np.array, y_pred: np.array) -> np.ndarray | float:
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


@maximize_metric
@add_metric_info("F-beta score is the weighted harmonic mean of precision and recall.")
@nb.njit
def fbeta(y_true: np.array, y_pred: np.array, beta: float = 1.0) -> np.ndarray | float:
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    if p + r == 0:
        return 0.0
    return (1 + beta**2) * p * r / (beta**2 * p + r)


@maximize_metric
@add_metric_info(
    "Matthews correlation coefficient is a correlation coefficient between the observed and predicted binary classifications."
)
@nb.njit
def confusion_matrix(y_true: np.array, y_pred: np.array) -> np.ndarray:
    tp = np.sum(np.logical_and(y_true == 1, y_pred == 1))
    fp = np.sum(np.logical_and(y_true == 0, y_pred == 1))
    fn = np.sum(np.logical_and(y_true == 1, y_pred == 0))
    tn = np.sum(np.logical_and(y_true == 0, y_pred == 0))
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
