"""Request validation, frozen inference, cold-start and serving parity tests."""

from dataclasses import replace
from types import SimpleNamespace

import duckdb
import numpy as np
import pytest

from src.features.history import load_feature_config
from src.models.candidate_features import prepare_snapshots
from src.models.final_catalog_evaluation import POLICY, SELECTED, write_shard
from src.models.inference import (
    RecommendationEngine,
    smoke_reference_queries,
    validate_request,
    verify_recommendation_parity,
)

TIMESTAMP = 1500000601
CATALOG = np.array([10, 20, 30, 40, 50], dtype=np.int32)


class FakeGenerator:
    catalog = SimpleNamespace(movie_ids=CATALOG)

    def recommend(self, user, seen, liked, budget):
        assert np.isin(liked, seen).all()
        items = self.catalog.movie_ids[~np.isin(self.catalog.movie_ids, seen)]
        return {POLICY: items[:budget]}, bool(len(seen))


class FakeRanker:
    def predict(self, matrix):
        assert matrix.dtype == np.float32
        assert matrix.shape[1] == 64
        assert np.isfinite(matrix).all()
        return np.sum(matrix, axis=1, dtype=np.float64)


@pytest.fixture
def engine():
    config = load_feature_config()
    connection = duckdb.connect()
    service = None
    try:
        connection.execute("""
            CREATE TABLE train_split (
                userId INTEGER, movieId INTEGER, rating FLOAT, timestamp BIGINT,
                liked UTINYINT, relevance UTINYINT
            );
            INSERT INTO train_split VALUES
                (1, 10, 4, 1500000100, 1, 2),
                (1, 20, 2, 1500000200, 0, 0),
                (2, 30, 5, 1500000300, 1, 3),
                (2, 40, 4.5, 1500000400, 1, 3),
                (2, 50, 3.0, 1500000500, 0, 1),
                (1, 10, 5, 1500000600, 1, 3);
            INSERT INTO train_split
                SELECT 3, movieId, 4, 1500000600, 1, 2
                FROM (VALUES (10), (20), (30), (40), (50)) AS v(movieId);
            CREATE TABLE movies (movieId INTEGER, title VARCHAR, genres VARCHAR);
            INSERT INTO movies VALUES
                (10, 'Example A (1999)', 'Action|Drama'),
                (20, 'Example B (2004)', 'Drama'),
                (30, 'Example C (2010)', 'Action|Comedy'),
                (40, 'Example D (2000)', 'Comedy'),
                (50, 'Example E (2003)', 'Action');
        """).fetchall()
        prepare_snapshots(connection, config)
        metadata = {
            int(movie): (title, genres)
            for movie, title, genres in connection.execute(
                "SELECT movieId, title, genres FROM movies"
            ).fetchall()
        }
        service = RecommendationEngine(
            connection,
            FakeGenerator(),
            FakeRanker(),
            metadata,
            config,
            TIMESTAMP,
            1,
            {"startup_seconds": 0.0},
        )
        yield service
    finally:
        if service is None:
            connection.close()
        else:
            service.close()


@pytest.mark.parametrize(
    ("user_id", "top_k"),
    [
        (0, 10),
        (-1, 10),
        (True, 10),
        (1.0, 10),
        ("1", 10),
        (2**31, 10),
        (1, 0),
        (1, 201),
        (1, True),
        (1, 2.0),
    ],
)
def test_invalid_requests(user_id, top_k):
    with pytest.raises(ValueError):
        validate_request(user_id, top_k)


def test_valid_request_limits():
    validate_request(1, 1)
    validate_request(2**31 - 1, 200)


def test_warm_user_seen_exclusion_and_metadata(engine):
    result = engine.recommend(1, 200)
    assert result.ranking_policy == SELECTED
    assert result.retrieval_policy == POLICY
    assert result.query_timestamp == TIMESTAMP
    assert not result.user_is_cold
    assert result.retrieval_personalized
    assert result.training_seen_movies == 2
    assert result.candidate_count == 3
    assert {item.movie_id for item in result.recommendations} == {30, 40, 50}
    assert [item.rank for item in result.recommendations] == [1, 2, 3]
    assert sorted(item.retrieval_rank for item in result.recommendations) == [1, 2, 3]
    assert all(0 <= item.score <= 1 for item in result.recommendations)
    assert all(item.title and item.genres for item in result.recommendations)


def test_cold_user_gets_fallback_and_ranker(engine):
    result = engine.recommend(4, 200)
    assert result.user_is_cold
    assert not result.retrieval_personalized
    assert result.training_seen_movies == 0
    assert result.candidate_count == 5
    assert {item.movie_id for item in result.recommendations} == set(CATALOG)


def test_full_candidate_scoring_before_top_k_and_repeated_queries(engine):
    full = engine.recommend(1, 200)
    engine.recommend(4, 2)
    after = engine.recommend(1, 2)
    assert after.candidate_count == full.candidate_count
    assert after.recommendations == full.recommendations[:2]


def test_no_unseen_movies_is_valid_empty_result(engine):
    result = engine.recommend(3, 10)
    assert not result.user_is_cold
    assert result.training_seen_movies == len(CATALOG)
    assert result.candidate_count == 0
    assert result.recommendations == ()


def test_engine_close_is_idempotent(engine):
    engine.close()
    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.recommend(1, 1)


def test_smoke_parity_and_rank_mismatch(engine):
    result = engine.recommend(1, 200)
    items = result.recommendations
    reference = {
        "userId": np.full(len(items), 1),
        "movieId": np.array([item.movie_id for item in items]),
        "timestamp": np.full(len(items), TIMESTAMP),
        "user_is_cold": np.zeros(len(items)),
        "retrieval_rank": np.array([item.retrieval_rank for item in items]),
        "recommendation_rank": np.array([item.rank for item in items]),
        "ranker_score": np.array([item.ranker_score for item in items]),
        "final_score": np.array([item.score for item in items]),
    }
    assert verify_recommendation_parity(result, reference) == 0
    altered = replace(
        result, recommendations=(replace(items[0], retrieval_rank=99), *items[1:])
    )
    with pytest.raises(ValueError, match="ordering differs"):
        verify_recommendation_parity(altered, reference)
    altered = replace(result, recommendations=(replace(items[0], score=-1), *items[1:]))
    with pytest.raises(ValueError, match="scores differ"):
        verify_recommendation_parity(altered, reference)


def test_reference_cohort_selection(tmp_path):
    context = {
        "userId": np.array([1, 1, 4, 4], dtype=np.int32),
        "movieId": np.array([30, 40, 10, 20], dtype=np.int32),
        "timestamp": np.full(4, TIMESTAMP, dtype=np.int64),
        "retrieval_rank": np.array([1, 2, 1, 2], dtype=np.int32),
        "cold_flag": np.array([0, 0, 1, 1], dtype=np.uint8),
    }
    entry = write_shard(
        tmp_path / "ref.parquet", context, np.arange(4, dtype=float), TIMESTAMP
    )
    cases = smoke_reference_queries(tmp_path, [entry], per_cohort=1)
    assert [user for user, _ in cases] == [1, 4]
    assert [len(data["movieId"]) for _, data in cases] == [2, 2]
    with pytest.raises(ValueError, match="Duplicate smoke"):
        smoke_reference_queries(tmp_path, [entry, entry], per_cohort=1)
    with pytest.raises(ValueError, match="Insufficient"):
        smoke_reference_queries(tmp_path, [entry], per_cohort=2)
