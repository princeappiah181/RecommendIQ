"""Tests for leakage-aware historical feature construction."""

import duckdb
import pytest

from src.features.history import (
    HISTORICAL_FEATURES,
    INTERACTION_COLUMNS,
    build_all_history_features,
    build_evaluation_history,
    historical_window,
    load_feature_config,
)


@pytest.fixture
def history_config():
    """Provide historical feature configuration."""

    return load_feature_config()["history"]


@pytest.fixture
def connection():
    """Create a controlled temporal recommendation dataset."""

    with duckdb.connect() as con:
        for partition in (
            "train",
            "validation",
            "test",
        ):
            con.execute(f"""
                CREATE TABLE {partition}_split (
                    userId INTEGER,
                    movieId INTEGER,
                    rating FLOAT,
                    timestamp BIGINT,
                    liked UTINYINT,
                    relevance UTINYINT
                )
            """)

        con.execute("""
            INSERT INTO train_split VALUES
                (1, 10, 5.0, 100, 1, 3),
                (1, 20, 3.0, 200, 0, 1),
                (1, 30, 4.0, 200, 1, 2),
                (2, 10, 2.0, 200, 0, 0),
                (1, 40, 5.0, 300, 1, 3),
                (2, 20, 4.0, 400, 1, 2)
        """)

        con.execute("""
            INSERT INTO validation_split VALUES
                (1, 50, 4.0, 500, 1, 2),
                (3, 10, 5.0, 600, 1, 3),
                (3, 60, 2.0, 700, 0, 0)
        """)

        con.execute("""
            INSERT INTO test_split VALUES
                (2, 30, 4.0, 800, 1, 2),
                (3, 20, 5.0, 900, 1, 3)
        """)

        yield con


@pytest.fixture
def feature_connection(
    connection,
    history_config,
):
    """Register all historical feature views."""

    build_all_history_features(
        connection,
        history_config,
    )

    return connection


def test_feature_configuration():
    config = load_feature_config()

    assert config["history"]["enabled"]
    assert config["history"]["exclude_current_timestamp"]

    assert config["history"]["evaluation_strategy"] == "frozen_training"


def test_feature_count():
    assert len(HISTORICAL_FEATURES) == 21

    assert len(set(HISTORICAL_FEATURES)) == 21


def test_target_exclusion():
    assert not set(HISTORICAL_FEATURES).intersection(INTERACTION_COLUMNS)


def test_historical_window():
    window = historical_window("userId")

    assert "PARTITION BY userId" in window
    assert "AND 1 PRECEDING" in window


def test_invalid_historical_entity():
    with pytest.raises(ValueError):
        historical_window("invalid_column")


def test_initial_user_history(feature_connection):
    result = feature_connection.execute("""
        SELECT
            user_rating_count,
            user_mean_rating,
            user_is_cold
        FROM train_history_features
        WHERE timestamp = 100
    """).fetchone()

    assert result == (0, 2.75, 1)


def test_same_timestamp_exclusion(feature_connection):
    rows = feature_connection.execute("""
        SELECT
            user_rating_count,
            user_mean_rating
        FROM train_history_features
        WHERE userId = 1
            AND timestamp = 200
        ORDER BY movieId
    """).fetchall()

    assert rows == [
        (1, 5.0),
        (1, 5.0),
    ]


def test_historical_user_mean(feature_connection):
    result = feature_connection.execute("""
        SELECT
            user_rating_count,
            user_mean_rating
        FROM train_history_features
        WHERE userId = 1
            AND timestamp = 300
    """).fetchone()

    assert result == (3, 4.0)


def test_historical_user_std(feature_connection):
    value = feature_connection.execute("""
        SELECT user_rating_std
        FROM train_history_features
        WHERE userId = 1
            AND timestamp = 300
    """).fetchone()[0]

    assert value == pytest.approx((2 / 3) ** 0.5)


def test_historical_user_min_max(feature_connection):
    result = feature_connection.execute("""
        SELECT
            user_min_rating,
            user_max_rating
        FROM train_history_features
        WHERE userId = 1
            AND timestamp = 300
    """).fetchone()

    assert result == (3.0, 5.0)


def test_historical_positive_ratio(feature_connection):
    value = feature_connection.execute("""
        SELECT user_positive_ratio
        FROM train_history_features
        WHERE userId = 1
            AND timestamp = 300
    """).fetchone()[0]

    assert value == pytest.approx(2 / 3)


def test_historical_movie_features(feature_connection):
    result = feature_connection.execute("""
        SELECT
            movie_rating_count,
            movie_mean_rating,
            movie_is_cold
        FROM train_history_features
        WHERE userId = 2
            AND movieId = 10
    """).fetchone()

    assert result == (1, 5.0, 0)


def test_global_timestamp_exclusion(feature_connection):
    rows = feature_connection.execute("""
        SELECT
            global_rating_count,
            global_mean_rating
        FROM train_history_features
        WHERE timestamp = 200
    """).fetchall()

    assert rows == [
        (1, 5.0),
        (1, 5.0),
        (1, 5.0),
    ]


def test_global_fallback(feature_connection):
    result = feature_connection.execute("""
        SELECT
            user_rating_count,
            user_mean_rating,
            user_is_cold
        FROM train_history_features
        WHERE userId = 2
            AND timestamp = 200
    """).fetchone()

    assert result == (0, 5.0, 1)


def test_user_recency(feature_connection):
    value = feature_connection.execute("""
        SELECT user_days_since_last_rating
        FROM train_history_features
        WHERE userId = 1
            AND timestamp = 300
    """).fetchone()[0]

    assert value == pytest.approx(100 / 86400)


def test_user_history_duration(feature_connection):
    value = feature_connection.execute("""
        SELECT user_history_days
        FROM train_history_features
        WHERE userId = 1
            AND timestamp = 300
    """).fetchone()[0]

    assert value == pytest.approx(100 / 86400)


def test_missing_recency(feature_connection):
    value = feature_connection.execute("""
        SELECT user_days_since_last_rating
        FROM train_history_features
        WHERE timestamp = 100
    """).fetchone()[0]

    assert value == -1.0


def test_frozen_user_history(feature_connection):
    result = feature_connection.execute("""
        SELECT
            user_rating_count,
            user_mean_rating
        FROM validation_history_features
        WHERE userId = 1
    """).fetchone()

    assert result == (4, 4.25)


def test_cold_user(feature_connection):
    result = feature_connection.execute("""
        SELECT
            user_rating_count,
            user_is_cold
        FROM validation_history_features
        WHERE userId = 3
            AND movieId = 10
    """).fetchone()

    assert result == (0, 1)


def test_cold_movie(feature_connection):
    result = feature_connection.execute("""
        SELECT
            movie_rating_count,
            movie_is_cold
        FROM validation_history_features
        WHERE movieId = 50
    """).fetchone()

    assert result == (0, 1)


def test_double_cold_start(feature_connection):
    result = feature_connection.execute("""
        SELECT
            user_is_cold,
            movie_is_cold
        FROM validation_history_features
        WHERE userId = 3
            AND movieId = 60
    """).fetchone()

    assert result == (1, 1)


def test_validation_history_is_frozen(
    feature_connection,
):
    rows = feature_connection.execute("""
        SELECT user_rating_count
        FROM validation_history_features
        WHERE userId = 3
    """).fetchall()

    assert rows == [(0,), (0,)]


def test_test_excludes_validation_history(
    feature_connection,
):
    result = feature_connection.execute("""
        SELECT
            user_rating_count,
            user_is_cold,
            global_rating_count
        FROM test_history_features
        WHERE userId = 3
    """).fetchone()

    assert result == (0, 1, 6)


@pytest.mark.parametrize(
    ("partition", "expected_count"),
    [
        ("train", 6),
        ("validation", 3),
        ("test", 2),
    ],
)
def test_record_conservation(
    feature_connection,
    partition,
    expected_count,
):
    count = feature_connection.execute(f"""
        SELECT COUNT(*)
        FROM {partition}_history_features
    """).fetchone()[0]

    assert count == expected_count


def test_output_schema(feature_connection):
    columns = feature_connection.execute("""
        DESCRIBE train_history_features
    """).fetchall()

    names = tuple(row[0] for row in columns)

    assert names == (INTERACTION_COLUMNS + HISTORICAL_FEATURES)


def test_target_preservation(feature_connection):
    result = feature_connection.execute("""
        SELECT COUNT(*)
        FROM train_split s

        ANTI JOIN train_history_features f
            ON s.userId = f.userId
            AND s.movieId = f.movieId
            AND s.rating = f.rating
            AND s.timestamp = f.timestamp
            AND s.liked = f.liked
            AND s.relevance = f.relevance
    """).fetchone()[0]

    assert result == 0


def test_no_null_features(feature_connection):
    condition = " OR ".join(f"{name} IS NULL" for name in HISTORICAL_FEATURES)

    for partition in (
        "train",
        "validation",
        "test",
    ):
        count = feature_connection.execute(f"""
            SELECT COUNT(*)
            FROM {partition}_history_features
            WHERE {condition}
        """).fetchone()[0]

        assert count == 0


def test_invalid_evaluation_partition(
    feature_connection,
    history_config,
):
    with pytest.raises(ValueError):
        build_evaluation_history(
            feature_connection,
            "train",
            history_config,
        )


def test_temporal_overlap_rejected(
    feature_connection,
    history_config,
):
    feature_connection.execute("""
        UPDATE validation_split
        SET timestamp = 100
    """)

    with pytest.raises(ValueError):
        build_evaluation_history(
            feature_connection,
            "validation",
            history_config,
        )
