"""Calibration and cold-start diagnostics for binary preference models."""

from typing import Any

import numpy as np

from src.evaluation.baseline_metrics import classification_metrics


def probability_vectors(actual: Any, probability: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate unmasked, aligned binary labels and bounded probabilities."""
    for values in (actual, probability):
        if np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)):
            raise ValueError("Masked values are not valid probability inputs.")
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(probability, dtype=np.float64)
    if (
        y.ndim != 1
        or y.size == 0
        or y.shape != p.shape
        or not np.isin(y, (0, 1)).all()
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Expected aligned binary labels and probabilities in [0, 1].")
    return y, p


def calibration_summary(
    actual: Any, probability: Any, n_bins: int = 10
) -> dict[str, Any]:
    """Return fixed-width reliability bins and interaction-weighted ECE."""
    y, p = probability_vectors(actual, probability)
    if (
        not isinstance(n_bins, int)
        or isinstance(n_bins, bool)
        or not 2 <= n_bins <= 100
    ):
        raise ValueError("Calibration bin count must be an integer from 2 to 100.")
    indices = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    counts = np.bincount(indices, minlength=n_bins)
    confidence = np.bincount(indices, weights=p, minlength=n_bins)
    positives = np.bincount(indices, weights=y, minlength=n_bins)
    ece = float(np.abs(confidence - positives).sum() / y.size)
    bins = []
    for index, count in enumerate(counts):
        bins.append(
            {
                "lower": index / n_bins,
                "upper": (index + 1) / n_bins,
                "rows": int(count),
                "mean_probability": float(confidence[index] / count) if count else None,
                "observed_positive_rate": (
                    float(positives[index] / count) if count else None
                ),
            }
        )
    return {
        "binning": "equal_width_left_closed_final_bin_right_closed",
        "n_bins": n_bins,
        "expected_calibration_error": ece,
        "mean_probability": float(p.mean()),
        "observed_positive_rate": float(y.mean()),
        "bins": bins,
    }


def classification_cohorts(
    actual: Any,
    probability: Any,
    user_cold: Any,
    movie_cold: Any,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate all four mutually exclusive interaction-level history cohorts."""
    y, p = probability_vectors(actual, probability)
    for flags in (user_cold, movie_cold):
        if np.ma.isMaskedArray(flags) and np.any(np.ma.getmaskarray(flags)):
            raise ValueError("Cold-start flags must not be masked.")
    uc = np.asarray(user_cold)
    mc = np.asarray(movie_cold)
    if (
        uc.shape != y.shape
        or mc.shape != y.shape
        or not np.isin(uc, (0, 1)).all()
        or not np.isin(mc, (0, 1)).all()
    ):
        raise ValueError("Cold-start flags must be aligned binary vectors.")
    if not 0 < threshold < 1:
        raise ValueError("Classification threshold must be in (0, 1).")
    masks = {
        "warm_user_warm_movie": (uc == 0) & (mc == 0),
        "cold_user_warm_movie": (uc == 1) & (mc == 0),
        "warm_user_cold_movie": (uc == 0) & (mc == 1),
        "cold_user_cold_movie": (uc == 1) & (mc == 1),
    }
    result = {}
    for name, mask in masks.items():
        count = int(mask.sum())
        result[name] = {
            "rows": count,
            "positive_rate": float(y[mask].mean()) if count else None,
            "metrics": (
                classification_metrics(y[mask], p[mask], threshold=threshold)
                if count
                else None
            ),
        }
    return result


def probability_diagnostics(
    actual: Any,
    probability: Any,
    user_cold: Any,
    movie_cold: Any,
    *,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Evaluate discrimination, decision quality, reliability and cohorts."""
    y, p = probability_vectors(actual, probability)
    return {
        **classification_metrics(y, p, threshold=threshold),
        "calibration": calibration_summary(y, p, n_bins),
        "cohorts": classification_cohorts(
            y, p, user_cold, movie_cold, threshold=threshold
        ),
    }
