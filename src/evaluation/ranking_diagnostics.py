"""User-level ranking uncertainty and label-free score fusion."""

from typing import Any

import numpy as np
from scipy.stats import rankdata

from src.evaluation.ranking_metrics import RankingCohort


def per_user_percentile(users: Any, scores: Any) -> np.ndarray:
    """Scale within each candidate list; preserve ties with average ranks."""
    users = np.asarray(users)
    scores = np.asarray(scores, dtype=np.float64)
    if (
        users.ndim != 1
        or not users.size
        or users.shape != scores.shape
        or not np.issubdtype(users.dtype, np.integer)
        or not np.isfinite(scores).all()
        or np.any(users[1:] < users[:-1])
    ):
        raise ValueError("Expected sorted integer user IDs and aligned finite scores.")
    _, starts, sizes = np.unique(users, return_index=True, return_counts=True)
    result = np.empty_like(scores)
    for start, size in zip(starts, sizes, strict=True):
        end = start + size
        if size == 1:
            result[start:end] = 0.5
        else:
            result[start:end] = (rankdata(scores[start:end], method="average") - 1) / (
                size - 1
            )
    return result


def user_ndcg(cohort: RankingCohort, scores: Any, cutoff: int = 10) -> np.ndarray:
    """Return one NDCG value per eligible user, matching the shared metric."""
    scores = np.asarray(scores, dtype=np.float64)
    if (
        scores.shape != (cohort.input_rows,)
        or not np.isfinite(scores).all()
        or cutoff not in cohort.cutoffs
    ):
        raise ValueError("Invalid ranking scores or cutoff.")
    order = np.lexsort((cohort.movie_ids, -scores[cohort.indices], cohort.user_ids))
    ideal = np.lexsort((cohort.movie_ids, -cohort.relevance, cohort.user_ids))
    ranks = np.arange(cohort.indices.size) - np.repeat(cohort.starts, cohort.sizes)
    discount = np.where(ranks < cutoff, 1.0 / np.log2(ranks + 2.0), 0.0)
    gains = np.exp2(cohort.relevance) - 1.0
    dcg = np.add.reduceat(gains[order] * discount, cohort.starts)
    idcg = np.add.reduceat(gains[ideal] * discount, cohort.starts)
    return dcg / idcg


def paired_ndcg_bootstrap(
    reference: Any, candidate: Any, *, repetitions: int = 2000, seed: int = 42
) -> dict[str, Any]:
    """Bootstrap macro NDCG differences over paired eligible user queries."""
    baseline = np.asarray(reference, dtype=np.float64)
    predicted = np.asarray(candidate, dtype=np.float64)
    if (
        baseline.ndim != 1
        or baseline.size < 2
        or baseline.shape != predicted.shape
        or not np.isfinite(baseline).all()
        or not np.isfinite(predicted).all()
        or np.any((baseline < 0) | (baseline > 1 + 1e-12))
        or np.any((predicted < 0) | (predicted > 1 + 1e-12))
    ):
        raise ValueError("At least two aligned per-user NDCG values are required.")
    if (
        not isinstance(repetitions, int)
        or isinstance(repetitions, bool)
        or repetitions < 100
    ):
        raise ValueError("At least 100 bootstrap repetitions are required.")
    if seed < 0:
        raise ValueError("Bootstrap seed must be nonnegative.")
    difference = predicted - baseline
    rng = np.random.default_rng(seed)
    samples = np.empty(repetitions)
    batch_size = min(128, max(1, 1_000_000 // baseline.size))
    for start in range(0, repetitions, batch_size):
        end = min(start + batch_size, repetitions)
        draws = rng.integers(0, baseline.size, size=(end - start, baseline.size))
        samples[start:end] = difference[draws].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "users": int(baseline.size),
        "repetitions": repetitions,
        "seed": seed,
        "delta": float(difference.mean()),
        "ci95_lower": float(low),
        "ci95_upper": float(high),
        "direction": "candidate_minus_reference",
    }


def cold_user_ndcg(
    cohort: RankingCohort, per_user: Any, cold_flags: Any
) -> dict[str, Any]:
    """Summarize eligible user queries without changing their candidate lists."""
    flags = np.asarray(cold_flags)
    values = np.asarray(per_user, dtype=np.float64)
    if (
        flags.shape != (cohort.input_rows,)
        or not np.isin(flags, (0, 1)).all()
        or values.shape != cohort.sizes.shape
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid cold flags or per-user NDCG values.")
    selected = flags[cohort.indices]
    minimum = np.minimum.reduceat(selected, cohort.starts)
    maximum = np.maximum.reduceat(selected, cohort.starts)
    if not np.array_equal(minimum, maximum):
        raise ValueError("Validation user cold-start status must be frozen per user.")
    result = {}
    for name, mask in (("warm_users", minimum == 0), ("cold_users", minimum == 1)):
        result[name] = {
            "eligible_users": int(mask.sum()),
            "ndcg": float(values[mask].mean()) if mask.any() else None,
        }
    return result
