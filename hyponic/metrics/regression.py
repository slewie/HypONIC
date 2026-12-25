"""
This module contains metrics for evaluating regression models.
"""

from hyponic.metrics.decorators import (
    add_metric_aliases,
    add_metric_info,
    maximize_metric,
    minimize_metric,
)

import numpy as np


def _targets(y_true, y_pred):
    actual, predicted = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if actual.shape != predicted.shape or not actual.size or actual.ndim not in (1, 2):
        raise ValueError("Expected nonempty arrays of matching shape")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Regression targets and predictions must be finite")
    return actual, predicted


@add_metric_aliases("mean_absolute_error")
@add_metric_info("Mean Absolute Error (MAE) is the average of the absolute errors.")
@minimize_metric
def mae(y_true, y_pred) -> float:
    y, pred = _targets(y_true, y_pred)
    return float(np.abs(y - pred).mean())


@add_metric_aliases("mean_squared_error")
@add_metric_info(
    "Mean Squared Error (MSE) is the average of the squares of the errors."
)
@minimize_metric
def mse(y_true, y_pred) -> float:
    y, pred = _targets(y_true, y_pred)
    return float(np.mean((y - pred) ** 2))


@add_metric_aliases("root_mean_squared_error")
@add_metric_info(
    "Root Mean Squared Error (RMSE) is the square root of the average of the squared errors."
)
@minimize_metric
def rmse(y_true, y_pred) -> float:
    y, pred = _targets(y_true, y_pred)
    return float(np.sqrt(np.mean((y - pred) ** 2, axis=0)).mean())


@add_metric_aliases("root_mean_squared_log_error")
@add_metric_info("Root mean squared difference between log1p-transformed values.")
@minimize_metric
def rmsle(y_true, y_pred) -> float:
    y, pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if y.shape != pred.shape or not y.size or y.ndim not in (1, 2):
        raise ValueError("Expected nonempty arrays of matching shape")
    if any(not np.isfinite(a).all() or np.any(a <= -1) for a in (y, pred)):
        raise ValueError("RMSLE requires finite values greater than -1")
    diff = np.log1p(y) - np.log1p(pred)
    return float(np.sqrt(np.mean(diff**2, axis=0)).mean())


@maximize_metric
@add_metric_info(
    "R2 score is the proportion of the variance in the dependent variable that is predictable"
)
def r2(y_true, y_pred) -> float:
    y, pred = _targets(y_true, y_pred)
    if len(y) < 2:
        return float("nan")
    residual = np.sum((y - pred) ** 2, axis=0)
    total = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    ratio = np.divide(residual, total, out=np.zeros_like(total), where=total != 0)
    return float(np.where(total == 0, residual == 0, 1 - ratio).mean())


@maximize_metric
@add_metric_info(
    "Adjusted R2 score is the proportion of the variance in the dependent variable that is predictable"
)
def adjusted_r2(y_true: np.array, y_pred: np.array) -> np.ndarray:
    if len(y_true.shape) == 1:
        return r2(y_true, y_pred)
    return 1 - (1 - r2(y_true, y_pred)) * (len(y_true) - 1) / (
        len(y_true) - len(y_true[0]) - 1
    )


@minimize_metric
@add_metric_info(
    "Huber loss is a loss function used in robust regression, that is less sensitive to outliers"
)
def huber_loss(y_true: np.array, y_pred: np.array, delta: float = 1.0) -> np.ndarray:
    y, pred = _targets(y_true, y_pred)
    error = np.abs(y - pred)
    return float(
        np.sum(np.where(error <= delta, 0.5 * error**2, delta * (error - 0.5 * delta)))
    )
