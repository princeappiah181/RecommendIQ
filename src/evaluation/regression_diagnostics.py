"""Paired user-cluster uncertainty and cohort-level regression metrics."""

from typing import Any

import numpy as np

from src.evaluation.baseline_metrics import regression_metrics


def paired_user_bootstrap(
    actual: Any,
    baseline: Any,
    predicted: Any,
    users: Any,
    *,
    repetitions: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Resample users, preserving all their validation interactions.

    Deltas are model minus baseline, so negative values favor the model.
    Intervals are conditional on the fitted models and observed validation
    population, not estimates of training-run uncertainty.
    """
    y, b, p = (
        np.asarray(values, dtype=np.float64) for values in (actual, baseline, predicted)
    )
    users = np.asarray(users)
    if (
        y.ndim != 1
        or not y.size
        or not (y.shape == b.shape == p.shape == users.shape)
        or not all(np.isfinite(values).all() for values in (y, b, p, users))
    ):
        raise ValueError("Bootstrap inputs must be aligned, nonempty finite vectors.")
    if not np.issubdtype(users.dtype, np.integer):
        raise TypeError("User identifiers must be integers.")
    if repetitions < 100:
        raise ValueError("Use at least 100 bootstrap repetitions.")
    if seed < 0:
        raise ValueError("Bootstrap seed must be nonnegative.")

    _, groups = np.unique(users, return_inverse=True)
    counts = np.bincount(groups)
    n_users = counts.size
    if n_users < 2:
        raise ValueError("At least two users are required.")
    b_error = b - y
    p_error = p - y
    b_sq = np.bincount(groups, weights=b_error**2)
    p_sq = np.bincount(groups, weights=p_error**2)
    b_abs = np.bincount(groups, weights=np.abs(b_error))
    p_abs = np.bincount(groups, weights=np.abs(p_error))

    rng = np.random.default_rng(seed)
    rmse_deltas = np.empty(repetitions)
    mae_deltas = np.empty(repetitions)
    # Bound the user-index matrix even for large validation samples.
    batch_size = min(128, max(1, 1_000_000 // n_users))
    for start in range(0, repetitions, batch_size):
        end = min(start + batch_size, repetitions)
        draws = rng.integers(0, n_users, size=(end - start, n_users))
        denominator = counts[draws].sum(axis=1)
        rmse_deltas[start:end] = np.sqrt(
            p_sq[draws].sum(axis=1) / denominator
        ) - np.sqrt(b_sq[draws].sum(axis=1) / denominator)
        mae_deltas[start:end] = (
            p_abs[draws].sum(axis=1) - b_abs[draws].sum(axis=1)
        ) / denominator

    def summarize(observed: float, samples: np.ndarray) -> dict[str, float | bool]:
        lower, upper = np.quantile(samples, [0.025, 0.975])
        return {
            "delta": float(observed),
            "ci95_lower": float(lower),
            "ci95_upper": float(upper),
            "interval_excludes_zero": bool(lower > 0 or upper < 0),
        }

    return {
        "users": int(n_users),
        "repetitions": repetitions,
        "seed": seed,
        "rmse": summarize(
            np.sqrt(np.mean(p_error**2)) - np.sqrt(np.mean(b_error**2)),
            rmse_deltas,
        ),
        "mae": summarize(
            np.mean(np.abs(p_error)) - np.mean(np.abs(b_error)),
            mae_deltas,
        ),
    }


def cohort_metrics(
    actual: np.ndarray,
    baseline: np.ndarray,
    predicted: np.ndarray,
    users: np.ndarray,
    user_cold: np.ndarray,
    movie_cold: np.ndarray,
) -> dict[str, Any]:
    """Compare four mutually exclusive user/movie history cohorts."""
    arrays = [
        np.asarray(values)
        for values in (actual, baseline, predicted, users, user_cold, movie_cold)
    ]
    y, b, p, u, uc, mc = arrays
    if any(values.ndim != 1 or values.shape != y.shape for values in arrays):
        raise ValueError("Cohort inputs must be aligned vectors.")
    if not np.isin(uc, (0, 1)).all() or not np.isin(mc, (0, 1)).all():
        raise ValueError("Cold-start flags must be binary.")

    masks = {
        "warm_user_warm_movie": (uc == 0) & (mc == 0),
        "cold_user_warm_movie": (uc == 1) & (mc == 0),
        "warm_user_cold_movie": (uc == 0) & (mc == 1),
        "cold_user_cold_movie": (uc == 1) & (mc == 1),
    }
    report = {}
    for name, mask in masks.items():
        rows = int(mask.sum())
        item = {"rows": rows, "users": int(np.unique(u[mask]).size)}
        if rows:
            baseline_metrics = regression_metrics(y[mask], b[mask])
            model_metrics = regression_metrics(y[mask], p[mask])
            item.update(
                {
                    "baseline": baseline_metrics,
                    "model": model_metrics,
                    "rmse_delta": model_metrics["rmse"] - baseline_metrics["rmse"],
                    "mae_delta": model_metrics["mae"] - baseline_metrics["mae"],
                }
            )
        report[name] = item
    return report
