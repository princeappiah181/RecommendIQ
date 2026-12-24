"""Label isolation, frozen feature parity and candidate integrity tests."""

import duckdb
import numpy as np
import pytest

from src.features.affinity import (
    build_affinity_features,
    build_evaluation_genre_history,
)
from src.features.content import attach_content_features
from src.features.history import build_evaluation_history, load_feature_config
from src.models.candidate_features import (
    CANDIDATE_SCHEMA,
    KEY_COLUMNS,
    KEY_SCHEMA,
    POLICY,
    QUERY_FEATURE_SCHEMA,
    build_query_features,
    columns,
    generate_candidates,
    prepare_snapshots,
    register_candidate_requests,
    require_same_keys,
    schema,
    validate_feature_rows,
    validate_keys,
    verify_parity,
    verify_retrieval_metrics,
)
from src.models.dataset import FEATURE_COLUMNS


@pytest.fixture
def feature_data():
    config = load_feature_config()
    with duckdb.connect() as connection:
        connection.execute("""
            CREATE TABLE train_split (
                userId INTEGER, movieId INTEGER, rating FLOAT, timestamp BIGINT,
                liked UTINYINT, relevance UTINYINT
            );
            INSERT INTO train_split VALUES
                (1, 10, 4, 1500000100, 1, 2),
                (1, 20, 2, 1500000200, 0, 0),
                (2, 10, 5, 1500000300, 1, 3),
                (2, 30, 4.5, 1500000400, 1, 3);
            CREATE TABLE movies (movieId INTEGER, title VARCHAR, genres VARCHAR);
            INSERT INTO movies VALUES
                (10, 'Example A (1999)', 'Action|Drama'),
                (20, 'Example B (2004)', 'Drama'),
                (30, 'Example C (2010)', 'Action|Comedy'),
                (40, 'Unknown', '(no genres listed)'),
                (50, 'Example D (2023)', 'Comedy');
            CREATE TABLE observed (
                userId INTEGER, movieId INTEGER, rating FLOAT, timestamp BIGINT,
                liked UTINYINT, relevance UTINYINT
            );
            INSERT INTO observed VALUES
                (1, 30, 1, 1500000500, 0, 0),
                (1, 40, 5, 1500000600, 1, 3),
                (3, 10, 3, 1500000700, 0, 1),
                (3, 50, 4, 1500000800, 1, 2);
            CREATE VIEW requests AS
                SELECT userId, movieId, timestamp FROM observed;
        """)
        prepare_snapshots(connection, config)
        yield connection, config


def reference_features(connection, config):
    """Original labeled evaluation pipeline, used only as a fixture oracle."""
    connection.execute(
        "CREATE OR REPLACE TEMP VIEW validation_split AS SELECT * FROM observed"
    )
    build_evaluation_history(connection, "validation", config["history"])
    attach_content_features(connection, "validation", config["content"])
    build_evaluation_genre_history(connection, "validation")
    build_affinity_features(connection, "validation", config["genre_affinity"])
    connection.execute(f"""
        CREATE TEMP TABLE reference AS
        SELECT {columns(KEY_COLUMNS + FEATURE_COLUMNS)}
        FROM validation_affinity_features
    """)


def test_masked_feature_parity_all_cohorts(feature_data):
    connection, config = feature_data
    reference_features(connection, config)
    assert build_query_features(connection, "requests", "actual", config) == 4
    assert schema(connection, "actual") == QUERY_FEATURE_SCHEMA
    report = verify_parity(connection, "reference", "actual", atol=1e-8, rtol=1e-8)
    assert report["passed"]
    assert report["feature_mismatches"] == 0
    assert report["rows"] == 4
    assert len(report["cohorts"]) == 4
    assert len(report["features"]) == 64


def test_observed_label_mutation_invariance(feature_data):
    connection, config = feature_data
    build_query_features(connection, "requests", "before_features", config)
    connection.execute("UPDATE observed SET rating = 0.5, liked = 0, relevance = 0")
    build_query_features(connection, "requests", "after_features", config)
    result = verify_parity(
        connection, "before_features", "after_features", atol=0.0, rtol=0.0
    )
    assert result["feature_mismatches"] == 0


def test_reject_labeled_request_relation(feature_data):
    connection, config = feature_data
    with pytest.raises(ValueError, match="only userId"):
        build_query_features(connection, "observed", "actual", config)


def test_frozen_snapshot_boundary(feature_data):
    connection, config = feature_data
    connection.execute("UPDATE observed SET timestamp = 1500000400")
    with pytest.raises(ValueError, match="after training"):
        build_query_features(connection, "requests", "actual", config)


def test_candidate_output_schema_and_rank(feature_data):
    connection, config = feature_data
    ranks = {1: np.array([30]), 3: np.array([20, 10])}
    assert register_candidate_requests(connection, ranks, 1500000401) == 3
    assert schema(connection, "candidate_keys") == KEY_SCHEMA
    build_query_features(connection, "candidate_keys", "predictors", config)
    connection.execute(f"""
        CREATE TABLE final_candidates AS
        SELECT {columns(KEY_COLUMNS, "p")}, r.retrieval_rank,
               {columns(FEATURE_COLUMNS, "p")}
        FROM predictors p JOIN candidate_requests r
        USING (userId, movieId, timestamp)
    """)
    assert (
        validate_feature_rows(connection, "final_candidates", CANDIDATE_SCHEMA, 3) == 3
    )
    assert connection.execute("""
        SELECT userId, movieId, retrieval_rank, user_is_cold, movie_is_cold
        FROM final_candidates ORDER BY userId, retrieval_rank
    """).fetchall() == [(1, 30, 1, 0, 0), (3, 20, 1, 1, 0), (3, 10, 2, 1, 0)]


def test_duplicate_keys_rejected(feature_data):
    connection, config = feature_data
    connection.execute("INSERT INTO observed SELECT * FROM observed LIMIT 1")
    with pytest.raises(ValueError, match="duplicate"):
        build_query_features(connection, "requests", "actual", config)


def test_missing_key_is_detected(feature_data):
    connection, _ = feature_data
    connection.execute("CREATE TABLE incomplete AS SELECT * FROM requests LIMIT 3")
    with pytest.raises(ValueError, match="not conserved"):
        require_same_keys(connection, "requests", "incomplete")


def test_feature_mismatch_is_detected(feature_data):
    connection, config = feature_data
    build_query_features(connection, "requests", "before_features", config)
    connection.execute("CREATE TABLE after_features AS SELECT * FROM before_features")
    connection.execute(
        "UPDATE after_features SET user_mean_rating = user_mean_rating + 0.1"
    )
    with pytest.raises(ValueError, match="user_mean_rating"):
        verify_parity(
            connection, "before_features", "after_features", atol=1e-8, rtol=1e-8
        )


def test_nonfinite_feature_rejected(feature_data):
    connection, config = feature_data
    build_query_features(connection, "requests", "actual", config)
    connection.execute("UPDATE actual SET user_mean_rating = 'NaN'::DOUBLE")
    with pytest.raises(ValueError, match="nonfinite"):
        validate_feature_rows(connection, "actual", QUERY_FEATURE_SCHEMA, 4)


def test_empty_request_rejected(feature_data):
    connection, _ = feature_data
    connection.execute("DELETE FROM observed")
    with pytest.raises(ValueError, match="empty"):
        validate_keys(connection, "requests")


class FakeCatalog:
    movie_ids = np.array([10, 20, 30])


class FakeGenerator:
    catalog = FakeCatalog()

    def recommend(self, user, seen, liked, k):
        assert k == 2
        if user == 1:
            np.testing.assert_array_equal(seen, [10])
            np.testing.assert_array_equal(liked, [10])
            return {POLICY: np.array([20, 30])}, True
        assert len(seen) == 0
        assert len(liked) == 0
        return {POLICY: np.array([10, 20])}, False


def test_candidate_generation_uses_training_history_only():
    result, personalized = generate_candidates(
        FakeGenerator(), [1, 3], {1: (np.array([10]), np.array([1]))}, 2, 1
    )
    np.testing.assert_array_equal(result[1], [20, 30])
    np.testing.assert_array_equal(result[3], [10, 20])
    assert personalized == 1


def test_seen_candidate_rejected():
    class BadGenerator(FakeGenerator):
        def recommend(self, user, seen, liked, k):
            return {POLICY: np.array([10, 20])}, True

    with pytest.raises(ValueError, match="Invalid retrieved"):
        generate_candidates(
            BadGenerator(), [1], {1: (np.array([10]), np.array([1]))}, 2, 1
        )


def test_retrieval_comparison_uses_fixed_cutoff():
    benchmark = {"query_users": 1, "metrics": {"200": {"recall": 0.5}, "500": {}}}
    actual = {"query_users": 1, "metrics": {"200": {"recall": 0.5}}}
    verify_retrieval_metrics(actual, benchmark, 200)
    actual["metrics"]["200"]["recall"] = 0.6
    with pytest.raises(ValueError, match="could not be reproduced"):
        verify_retrieval_metrics(actual, benchmark, 200)
