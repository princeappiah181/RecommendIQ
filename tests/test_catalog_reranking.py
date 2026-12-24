"""Tests for fixed-pool model scoring, rank conservation and catalog metrics."""

import duckdb
import numpy as np
import pyarrow.parquet as pq
import pytest

from src.models.catalog_reranking import (
    COMPONENTS,
    FUSION,
    METHODS,
    RETRIEVAL,
    binary_ndcg,
    evaluate_catalog,
    export_scores,
    load_candidate_matrix,
    rank_orders,
    require_fields,
    score_candidates,
)
from src.models.dataset import FEATURE_COLUMNS, FEATURE_SCHEMA
from src.models.residual_regression import feature_subset


def context_fixture():
    return {
        "userId": np.array([1, 1, 1, 2, 2, 2], dtype=np.int32),
        "movieId": np.array([10, 20, 30, 10, 20, 30], dtype=np.int32),
        "timestamp": np.full(6, 1001, dtype=np.int64),
        "retrieval_rank": np.array([3, 1, 2, 1, 3, 2], dtype=np.int32),
        "cold_flag": np.array([0, 0, 0, 1, 1, 1], dtype=np.uint8),
        "base_rating": np.array([3.5, 3.5, 3.5, 4.0, 3.0, 2.0]),
        "base_preference": np.array([0.4, 0.5, 0.6, 0.7, 0.6, 0.5]),
    }


def score_fixture(context):
    return {
        RETRIEVAL: -context["retrieval_rank"].astype(np.float64),
        COMPONENTS[0]: np.array([3.0, 4.0, 5.0, 5.0, 4.0, 3.0]),
        COMPONENTS[1]: np.array([0.2, 0.3, 0.9, 0.9, 0.2, 0.1]),
        COMPONENTS[2]: np.array([0.1, 0.2, 0.3, 0.3, 0.2, 0.1]),
        FUSION: np.array([0.0, 0.5, 1.0, 1.0, 0.5, 0.0]),
    }


class FakeResidual:
    def predict(self, matrix):
        assert matrix.shape == (3, 36)
        return np.array([1.0, 2.0, -5.0])


class FakeClassifier:
    classes_ = np.array([0, 1])

    def predict_proba(self, matrix):
        assert matrix.shape == (6, 64)
        positive = np.array([0.1, 0.9, 0.5, 0.1, 0.2, 0.3])
        return np.column_stack((1.0 - positive, positive))


class FakeRanker:
    def predict(self, matrix):
        assert matrix.shape == (6, 64)
        return np.array([3.0, 2.0, 1.0, 1.0, 2.0, 3.0])


def test_exact_selected_model_routing_and_fusion():
    matrix = np.zeros((6, len(FEATURE_COLUMNS)), dtype=np.float32)
    context = context_fixture()
    subset, _ = feature_subset("history_affinity")
    bundle = {"feature_columns": subset, "estimator": FakeResidual()}
    result = score_candidates(matrix, context, bundle, FakeClassifier(), FakeRanker())
    np.testing.assert_allclose(result[COMPONENTS[0]], [4.5, 5.0, 0.5, 4.0, 3.0, 2.0])
    np.testing.assert_allclose(result[COMPONENTS[1]], [0.1, 0.9, 0.5, 0.7, 0.6, 0.5])
    np.testing.assert_allclose(result[COMPONENTS[2]], [3, 2, 1, 1, 2, 3])
    np.testing.assert_allclose(
        result[FUSION], [0.5, 2.5 / 3, 0.5 / 3, 2 / 3, 0.5, 1 / 3]
    )
    assert set(result) == set(METHODS)


def test_binary_ndcg_counts_missed_catalog_positives():
    # Only one of three known positives was retrieved; it appears first.
    actual = binary_ndcg([10, 99], {10, 20, 30}, 2)
    assert actual == pytest.approx(1.0 / (1.0 + 1.0 / np.log2(3)))
    assert binary_ndcg([99, 10], {10, 20}, 2) < actual
    assert binary_ndcg([99], {10}, 1) == 0.0
    assert binary_ndcg([10, 20], {10, 20}, 2) == pytest.approx(1.0)


def test_rank_order_conserves_pool_and_breaks_ties_by_movie():
    context = context_fixture()
    scores = score_fixture(context)
    scores[FUSION] = np.zeros(6)
    users, starts, sizes, orders = rank_orders(context, scores, 3, 2, 1001)
    np.testing.assert_array_equal(users, [1, 2])
    np.testing.assert_array_equal(starts, [0, 3])
    np.testing.assert_array_equal(sizes, [3, 3])
    np.testing.assert_array_equal(orders[FUSION], np.arange(6))
    np.testing.assert_array_equal(orders[RETRIEVAL], [1, 2, 0, 3, 5, 4])


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("movieId", [10, 10, 30, 10, 20, 30], "query keys"),
        ("timestamp", [1000, 1001, 1001, 1001, 1001, 1001], "timestamp"),
        ("retrieval_rank", [1, 1, 2, 1, 3, 2], "retrieval ranks"),
        ("cold_flag", [0, 1, 0, 1, 1, 1], "cohort flags"),
    ],
)
def test_invalid_query_metadata_rejected(field, value, match):
    context = context_fixture()
    scores = score_fixture(context)
    context[field] = np.array(value)
    with pytest.raises(ValueError, match=match):
        rank_orders(context, scores, 3, 2, 1001)


def test_nonfinite_score_rejected():
    context = context_fixture()
    scores = score_fixture(context)
    scores[FUSION][0] = np.nan
    with pytest.raises(ValueError, match="Invalid vector"):
        rank_orders(context, scores, 3, 2, 1001)


def test_catalog_evaluation_keeps_full_budget_recall_and_unreachable_positives():
    context = context_fixture()
    scores = score_fixture(context)
    grouped = rank_orders(context, scores, 200, 2, 1001)
    catalog = np.array([10, 20, 30, 40, 90])
    # User 1 has a seen item (90), a known retrieved positive (30),
    # a known missed positive (40), and an unreachable positive (999).
    history = {1: (np.array([90]), np.array([1]))}
    truth = {
        1: (np.array([30, 40, 90, 999]), np.array([1, 1, 1, 1])),
        2: (np.array([10, 20]), np.array([1, 0])),
    }
    result, paired = evaluate_catalog(
        context, grouped, catalog, history, truth, (5, 10, 20), 200, 100, 42
    )
    assert result[FUSION]["known_novel_positive_pairs"] == 3
    assert result[FUSION]["all_novel_positive_pairs"] == 4
    expected_recall = (0.5 + 1.0) / 2
    assert result[FUSION]["metrics"]["200"]["recall_known_macro"] == expected_recall
    assert result[FUSION]["metrics"]["200"] == result[RETRIEVAL]["metrics"]["200"]
    metrics = result[FUSION]["metrics"]["10"]
    assert metrics["ndcg_known_macro"] == pytest.approx(
        metrics["retrieval_oracle_ndcg_known_macro"]
    )
    assert (
        metrics["ndcg_known_macro"]
        > result[RETRIEVAL]["metrics"]["10"]["ndcg_known_macro"]
    )
    assert paired[FUSION]["delta"] > 0
    assert metrics["recall_all_novel_macro"] == pytest.approx((1 / 3 + 1) / 2)


def test_scored_artifact_contains_ranks_but_no_targets(tmp_path):
    context = context_fixture()
    scores = score_fixture(context)
    grouped = rank_orders(context, scores, 3, 2, 1001)
    path = tmp_path / "ranked.parquet"
    names = export_scores(path, context, scores, grouped)
    assert not {"rating", "liked", "relevance"} & set(names)
    table = pq.read_table(path).to_pydict()
    assert table["userId"] == [1, 1, 1, 2, 2, 2]
    assert table["movieId"] == [30, 20, 10, 10, 20, 30]
    assert table["recommendation_rank"] == [1, 2, 3, 1, 2, 3]
    assert table["retrieval_rank"] == [2, 1, 3, 1, 3, 2]


def test_label_free_matrix_uses_full_precision_priors():
    with duckdb.connect() as connection:
        values = {
            "user_rating_count": 10,
            "user_mean_rating": 4.0,
            "movie_rating_count": 20,
            "movie_mean_rating": 4.5,
            "global_mean_rating": 3.0,
            "global_positive_ratio": 0.4,
            "movie_positive_ratio": 0.7,
        }
        fields = ", ".join(
            f"CAST({values.get(name, 0)} AS {dtype}) AS {name}"
            for name, dtype in FEATURE_SCHEMA
        )
        connection.execute(f"""
            CREATE TABLE candidate_input AS
            SELECT 1::INTEGER AS userId, 10::INTEGER AS movieId,
                   1001::BIGINT AS timestamp, 1::INTEGER AS retrieval_rank,
                   {fields}
        """)
        matrix, context = load_candidate_matrix(connection, 1, 10.0)
        assert matrix.shape == (1, 64)
        assert matrix.dtype == np.float32
        # user prior 3.5; movie prior 4; global mean 3
        assert context["base_rating"][0] == pytest.approx(4.5)
        assert context["base_preference"][0] == pytest.approx(0.6)
        assert not {"rating", "liked", "relevance"} & set(context)


def test_provenance_mismatch_fails_closed():
    require_fields({"status": "passed"}, {"status": "passed"}, "Test")
    with pytest.raises(ValueError, match="test_evaluated"):
        require_fields({"test_evaluated": True}, {"test_evaluated": False}, "Test")
