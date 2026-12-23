"""Numerically safe regression and preference-classification metrics."""

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _vector(values: Any) -> np.ndarray:
    """Require a finite, nonempty numeric vector without masked values."""
    if np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)):
        raise ValueError("Masked or missing values are not valid metric inputs.")
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("Expected a nonempty, finite, one-dimensional vector.")
    return vector


def _aligned(actual: Any, predicted: Any) -> tuple[np.ndarray, np.ndarray]:
    y = _vector(actual)
    p = _vector(predicted)
    if y.shape != p.shape:
        raise ValueError("Actual and predicted values must have the same shape.")
    return y, p


def regression_metrics(actual: Any, predicted: Any) -> dict[str, float | None]:
    """Compute rating-scale errors; undefined R-squared is represented by None."""
    y, p = _aligned(actual, predicted)
    if np.any((y < 0.5) | (y > 5.0)) or np.any((p < 0.5 - 1e-12) | (p > 5.0 + 1e-12)):
        raise ValueError("Ratings and predictions must be in [0.5, 5.0].")
    p = np.clip(p, 0.5, 5.0)
    residual = y - p
    mse = float(np.mean(residual**2))
    variance = float(np.mean((y - y.mean()) ** 2))
    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(residual))),
        "mean_error_predicted_minus_actual": float(np.mean(-residual)),
        "r2": None if variance == 0.0 else 1.0 - mse / variance,
    }


def classification_metrics(
    actual: Any, probability: Any, *, threshold: float = 0.5
) -> dict[str, float | int | None]:
    """Compute thresholded and probabilistic metrics from positive probabilities."""
    y, p = _aligned(actual, probability)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Classification targets must be binary.")
    if np.any((p < -1e-12) | (p > 1.0 + 1e-12)):
        raise ValueError("Probabilities must be in [0, 1].")
    if not 0.0 < threshold < 1.0:
        raise ValueError("Classification threshold must be in (0, 1).")

    p = np.clip(p, 0.0, 1.0)
    prediction = p >= threshold
    positive = y == 1
    tp = int(np.count_nonzero(prediction & positive))
    fp = int(np.count_nonzero(prediction & ~positive))
    tn = int(np.count_nonzero(~prediction & ~positive))
    fn = int(np.count_nonzero(~prediction & positive))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    # Clip only for logarithms; retain original probabilities for other metrics.
    safe = np.clip(p, 1e-15, 1 - 1e-15)
    two_classes = 0 < tp + fn < y.size
    return {
        "roc_auc": float(roc_auc_score(y, p)) if two_classes else None,
        "average_precision": float(average_precision_score(y, p))
        if two_classes
        else None,
        "accuracy": (tp + tn) / y.size,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "log_loss": float(-np.mean(y * np.log(safe) + (1 - y) * np.log1p(-safe))),
        "brier_score": float(np.mean((p - y) ** 2)),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
    }
