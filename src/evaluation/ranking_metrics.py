"""Macro-averaged metrics for explicitly judged per-user candidate lists."""

from dataclasses import dataclass
from typing import Any

import numpy as np


def _vector(values: Any) -> np.ndarray:
    """Validate aligned, nonempty numeric inputs."""
    if np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)):
        raise ValueError("Ranking inputs must not contain masked values.")
    array = np.asarray(values)
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError("Ranking inputs must be nonempty finite vectors.")
    return array


def validate_cutoffs(cutoffs: tuple[int, ...]) -> tuple[int, ...]:
    """Return unique positive cutoffs in ascending order."""
    if not cutoffs or any(
        not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in cutoffs
    ):
        raise ValueError("Ranking cutoffs must be positive integers.")
    return tuple(sorted(set(cutoffs)))


@dataclass(frozen=True)
class RankingCohort:
    """Candidate rows and one fixed, eligible user cohort."""

    input_rows: int
    indices: np.ndarray
    user_ids: np.ndarray
    movie_ids: np.ndarray
    relevance: np.ndarray
    liked: np.ndarray
    sizes: np.ndarray
    starts: np.ndarray
    positives: np.ndarray
    cutoffs: tuple[int, ...]
    diagnostics: dict[str, int | float]


def prepare_ranking_cohort(
    user_ids: Any,
    movie_ids: Any,
    relevance: Any,
    liked: Any,
    cutoffs: tuple[int, ...] = (5, 10, 20),
) -> RankingCohort:
    """Select users with at least max(K) candidates and one liked item.

    Keeping the same users for all models and cutoffs avoids changes to the
    evaluation population when comparing results at different values of K.
    """
    cutoffs = validate_cutoffs(cutoffs)
    user, movie, truth, positive = (
        _vector(values) for values in (user_ids, movie_ids, relevance, liked)
    )
    if not (user.shape == movie.shape == truth.shape == positive.shape):
        raise ValueError("Ranking input vectors must have the same length.")
    if not (
        np.issubdtype(user.dtype, np.integer) and np.issubdtype(movie.dtype, np.integer)
    ):
        raise ValueError("User and movie identifiers must use integer types.")
    if not np.isin(truth, (0, 1, 2, 3)).all():
        raise ValueError("Relevance must contain grades 0, 1, 2 or 3.")
    if not np.isin(positive, (0, 1)).all() or not np.array_equal(
        positive == 1, truth >= 2
    ):
        raise ValueError("Liked labels must correspond to relevance grades 2 and 3.")

    truth = truth.astype(np.int64, copy=False)
    positive = positive.astype(np.int64, copy=False)
    order = np.lexsort((movie, user))
    ordered_users = user[order]
    ordered_movies = movie[order]
    duplicate = (ordered_users[1:] == ordered_users[:-1]) & (
        ordered_movies[1:] == ordered_movies[:-1]
    )
    if duplicate.any():
        raise ValueError("Only one candidate per user and movie is allowed.")

    _, starts, sizes = np.unique(ordered_users, return_index=True, return_counts=True)
    positive_counts = np.add.reduceat(positive[order], starts)
    long_enough = sizes >= max(cutoffs)
    eligible = long_enough & (positive_counts > 0)
    if not eligible.any():
        raise ValueError("No eligible users; choose smaller ranking cutoffs.")

    indices = order[np.repeat(eligible, sizes)]
    selected_sizes = sizes[eligible]
    selected_starts = np.concatenate(([0], np.cumsum(selected_sizes)[:-1]))
    return RankingCohort(
        input_rows=int(user.size),
        indices=indices,
        user_ids=user[indices],
        movie_ids=movie[indices],
        relevance=truth[indices],
        liked=positive[indices],
        sizes=selected_sizes,
        starts=selected_starts,
        positives=positive_counts[eligible],
        cutoffs=cutoffs,
        diagnostics={
            "candidate_rows": int(user.size),
            "candidate_users": int(sizes.size),
            "minimum_candidates_per_user": int(max(cutoffs)),
            "excluded_short_list_users": int(np.count_nonzero(~long_enough)),
            "excluded_no_liked_users": int(
                np.count_nonzero(long_enough & (positive_counts == 0))
            ),
            "eligible_users": int(np.count_nonzero(eligible)),
            "eligible_candidate_rows": int(indices.size),
            "eligible_user_fraction": float(np.mean(eligible)),
            "mean_eligible_candidates_per_user": float(np.mean(selected_sizes)),
        },
    )


def ranking_metrics(cohort: RankingCohort, scores: Any) -> dict[str, dict[str, float]]:
    """Compute NDCG, precision and recall at K for the same user cohort.

    Graded DCG uses exponential gain 2^relevance - 1 and log2 discounts.
    Precision and recall use liked as the binary relevant-item definition.
    Tied scores are resolved by ascending movieId.
    """
    raw = _vector(scores)
    if raw.size != cohort.input_rows:
        raise ValueError("Ranking score length differs from candidate rows.")
    selected_scores = raw[cohort.indices].astype(np.float64, copy=False)
    order = np.lexsort((cohort.movie_ids, -selected_scores, cohort.user_ids))
    ideal = np.lexsort((cohort.movie_ids, -cohort.relevance, cohort.user_ids))
    ranks = np.arange(cohort.indices.size) - np.repeat(cohort.starts, cohort.sizes)
    discounts = 1.0 / np.log2(ranks + 2)
    gains = np.exp2(cohort.relevance) - 1.0
    actual_gains = gains[order] * discounts
    ideal_gains = gains[ideal] * discounts
    liked_ranked = cohort.liked[order]

    results = {}
    for k in cohort.cutoffs:
        top = ranks < k
        dcg = np.add.reduceat(np.where(top, actual_gains, 0.0), cohort.starts)
        ideal_dcg = np.add.reduceat(np.where(top, ideal_gains, 0.0), cohort.starts)
        hits = np.add.reduceat(np.where(top, liked_ranked, 0), cohort.starts)
        results[str(k)] = {
            "ndcg": float(np.mean(dcg / ideal_dcg)),
            "precision": float(np.mean(hits / k)),
            "recall": float(np.mean(hits / cohort.positives)),
        }
    return results
