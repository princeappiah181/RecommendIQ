"""Tests for observed-candidate ranking metrics and candidate construction."""

import math

import duckdb
import numpy as np
import pytest

from src.evaluation.ranking_metrics import (
    prepare_ranking_cohort,
    ranking_metrics,
    validate_cutoffs,
)
from src.models.ranking_baselines import RANKING_MODELS, ranking_prediction_sql


def test_perfect_ranking():
    cohort = prepare_ranking_cohort(
        [1, 1, 1, 2, 2],
        [10, 20, 30, 10, 20],
        [3, 2, 0, 1, 2],
        [1, 1, 0, 0, 1],
        (1, 2),
    )
    result = ranking_metrics(cohort, [3, 2, 0, 1, 2])
    assert result["1"] == pytest.approx({"ndcg": 1.0, "precision": 1.0, "recall": 0.75})
    assert result["2"] == pytest.approx({"ndcg": 1.0, "precision": 0.75, "recall": 1.0})


def test_exponential_gain_and_discount():
    cohort = prepare_ranking_cohort([1, 1, 1], [1, 2, 3], [3, 2, 0], [1, 1, 0], (2,))
    metrics = ranking_metrics(cohort, [1, 0, 2])["2"]
    expected = (7 / math.log2(3)) / (7 + 3 / math.log2(3))
    assert metrics["ndcg"] == pytest.approx(expected)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)


def test_score_ties_resolve_by_movie_id():
    cohort = prepare_ranking_cohort([1, 1], [20, 10], [0, 3], [0, 1], (1,))
    assert ranking_metrics(cohort, [0.5, 0.5])["1"]["ndcg"] == 1.0


def test_same_eligible_users_at_every_cutoff():
    cohort = prepare_ranking_cohort(
        [1, 1, 2, 3, 3, 4, 4],
        [10, 20, 10, 10, 20, 10, 20],
        [3, 0, 3, 1, 0, 2, 0],
        [1, 0, 1, 0, 0, 1, 0],
        (1, 2),
    )
    assert cohort.diagnostics["candidate_users"] == 4
    assert cohort.diagnostics["eligible_users"] == 2
    assert cohort.diagnostics["excluded_short_list_users"] == 1
    assert cohort.diagnostics["excluded_no_liked_users"] == 1
    assert cohort.diagnostics["eligible_candidate_rows"] == 4
    metrics = ranking_metrics(cohort, [3, 0, 3, 1, 0, 2, 0])
    assert metrics["1"]["precision"] == 1.0
    assert metrics["2"]["precision"] == 0.5


def test_no_eligible_users():
    with pytest.raises(ValueError, match="No eligible"):
        prepare_ranking_cohort([1], [10], [3], [1], (2,))


def test_duplicate_candidates_rejected():
    with pytest.raises(ValueError, match="one candidate"):
        prepare_ranking_cohort([1, 1], [10, 10], [3, 0], [1, 0], (1,))


def test_inconsistent_binary_labels_rejected():
    with pytest.raises(ValueError, match="Liked labels"):
        prepare_ranking_cohort([1, 1], [10, 20], [3, 0], [0, 1], (1,))


def test_invalid_scores_rejected():
    cohort = prepare_ranking_cohort([1, 1], [10, 20], [3, 0], [1, 0], (1,))
    with pytest.raises(ValueError, match="length"):
        ranking_metrics(cohort, [0.5])
    with pytest.raises(ValueError, match="finite"):
        ranking_metrics(cohort, [0.5, float("nan")])


@pytest.mark.parametrize("cutoffs", [(), (0,), (-1, 5), (True,)])
def test_invalid_cutoffs(cutoffs):
    with pytest.raises(ValueError):
        validate_cutoffs(cutoffs)


def test_sorted_unique_cutoffs():
    assert validate_cutoffs((10, 5, 10, 1)) == (1, 5, 10)


@pytest.fixture
def connection():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE candidates_fixture AS
            SELECT * FROM (VALUES
                (1, 10, 100, 0, 0, 30, 2.0, 0.2, 3.0, 0.4, 10, 4.0, 2, 4.2),
                (1, 10, 200, 1, 3, 30, 2.0, 0.2, 3.0, 0.4, 10, 4.0, 2, 4.2),
                (1, 20, 200, 0, 1, 0, 2.75, 0.5, 3.0, 0.4, 0, 2.75, 0, 2.75),
                (2, 10, 200, 0, 0, 30, 2.0, 0.2, 3.0, 0.4, 10, 4.0, 2, 4.2)
            ) AS t(
                userId, movieId, timestamp, liked, relevance,
                movie_rating_count, movie_mean_rating, movie_positive_ratio,
                global_mean_rating, global_positive_ratio, user_rating_count,
                user_mean_rating, affinity_seen_genre_count, affinity_rating_weighted
            )
        """)
        yield con


def test_latest_interaction_deduplication_and_scores(connection):
    values = connection.execute(
        ranking_prediction_sql("candidates_fixture", 10, 42)
    ).fetchnumpy()
    assert len(values["userId"]) == 3
    warm = np.flatnonzero((values["userId"] == 1) & (values["movieId"] == 10))[0]
    assert values["liked"][warm] == 1
    assert values["relevance"][warm] == 3
    assert values["movie_popularity"][warm] == 30
    assert values["movie_mean_shrunk"][warm] == pytest.approx(2.25)
    assert values["movie_rate_shrunk"][warm] == pytest.approx(0.25)
    assert values["genre_affinity"][warm] == pytest.approx(4.2)
    assert values["hybrid_movie_affinity"][warm] == pytest.approx(3.225)
    cold = np.flatnonzero(values["movieId"] == 20)[0]
    assert values["movie_mean_shrunk"][cold] == 3.0
    assert values["genre_affinity"][cold] == 3.0


def test_ranking_scores_are_current_target_invariant(connection):
    query = ranking_prediction_sql("candidates_fixture", 10, 42)
    first = connection.execute(
        f"SELECT * FROM ({query}) ORDER BY userId, movieId"
    ).fetchnumpy()
    connection.execute("UPDATE candidates_fixture SET liked = 1 - liked, relevance = 0")
    second = connection.execute(
        f"SELECT * FROM ({query}) ORDER BY userId, movieId"
    ).fetchnumpy()
    for name in RANKING_MODELS:
        np.testing.assert_array_equal(first[name], second[name])
