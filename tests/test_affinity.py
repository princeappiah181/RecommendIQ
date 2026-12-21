"""Tests for personalized user-genre affinity features."""

from copy import deepcopy

import duckdb
import pytest

from src.features.affinity import (
    AFFINITY_FEATURES,
    build_affinity_features,
    build_all_affinity_features,
    build_evaluation_genre_history,
    validate_affinity_config,
)
from src.features.content import (
    CONTENT_FEATURES,
    build_all_content_features,
)
from src.features.history import (
    HISTORICAL_FEATURES,
    build_all_history_features,
    load_feature_config,
)


@pytest.fixture
def feature_config():
    """Load the feature configuration."""

    return load_feature_config()


@pytest.fixture
def connection(feature_config):
    """Create controlled movie and interaction histories."""

    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE movies (
                movieId INTEGER,
                title VARCHAR,
                genres VARCHAR
            )
        """)

        con.execute("""
            INSERT INTO movies VALUES
                (1, 'Action One (1990)', 'Action'),
                (2, 'Science One (1990)', 'Sci-Fi'),
                (3, 'Action Two (1990)', 'Action'),
                (4, 'Hybrid One (1990)', 'Action|Sci-Fi'),
                (5, 'Comedy One (1990)', 'Comedy'),
                (6, 'Unknown One (1990)', '(no genres listed)'),
                (7, 'Hybrid Two (1990)', 'Action|Sci-Fi'),
                (8, 'Action Three (1990)', 'Action'),
                (9, 'Comedy Two (1990)', 'Comedy'),
                (10, 'Action Four (1990)', 'Action'),
                (11, 'Action Five (1990)', 'Action')
        """)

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
                (1, 1, 5.0, 100, 1, 3),
                (1, 2, 3.0, 200, 0, 1),
                (1, 3, 4.0, 200, 1, 2),
                (1, 4, 5.0, 300, 1, 3),
                (1, 5, 2.0, 400, 0, 0),
                (1, 6, 3.0, 500, 0, 1),
                (2, 1, 2.0, 600, 0, 0)
        """)

        con.execute("""
            INSERT INTO validation_split VALUES
                (1, 7, 4.0, 700, 1, 2),
                (3, 8, 5.0, 800, 1, 3),
                (3, 9, 2.0, 900, 0, 0)
        """)

        con.execute("""
            INSERT INTO test_split VALUES
                (1, 10, 5.0, 1000, 1, 3),
                (3, 11, 4.0, 1100, 1, 2)
        """)

        build_all_history_features(
            con,
            feature_config["history"],
        )

        build_all_content_features(
            con,
            feature_config["content"],
        )

        build_all_affinity_features(
            con,
            feature_config["genre_affinity"],
        )

        yield con


def test_affinity_configuration(feature_config):
    validate_affinity_config(feature_config["genre_affinity"])


@pytest.mark.parametrize(
    "value",
    [0.0, -1.0, float("inf"), float("nan")],
)
def test_invalid_smoothing(feature_config, value):
    config = deepcopy(feature_config["genre_affinity"])

    config["smoothing"]["rating_alpha"] = value

    with pytest.raises(
        ValueError,
        match="Invalid smoothing",
    ):
        validate_affinity_config(config)


def test_affinity_feature_count():
    assert len(AFFINITY_FEATURES) == 15
    assert len(set(AFFINITY_FEATURES)) == 15


def test_combined_feature_count():
    features = HISTORICAL_FEATURES + CONTENT_FEATURES + AFFINITY_FEATURES

    assert len(features) == 64
    assert len(set(features)) == 64


def test_movie_genre_bridge(connection):
    count = connection.execute("""
        SELECT COUNT(*)
        FROM movie_genre_bridge
        WHERE movieId = 4
    """).fetchone()[0]

    assert count == 2


def test_missing_genre_bridge(connection):
    count = connection.execute("""
        SELECT COUNT(*)
        FROM movie_genre_bridge
        WHERE movieId = 6
    """).fetchone()[0]

    assert count == 0


def test_initial_genre_history(connection):
    result = connection.execute("""
        SELECT
            affinity_support_sum,
            affinity_is_cold,
            affinity_rating_mean

        FROM train_affinity_features

        WHERE userId = 1
            AND movieId = 1
    """).fetchone()

    assert result == (0, 1, 2.75)


def test_same_timestamp_exclusion(connection):
    result = connection.execute("""
        SELECT genre_rating_count

        FROM train_genre_history

        WHERE userId = 1
            AND movieId = 3
    """).fetchone()[0]

    assert result == 1


def test_genre_specific_history(connection):
    result = connection.execute("""
        SELECT genre_rating_count

        FROM train_genre_history

        WHERE userId = 1
            AND movieId = 2
    """).fetchone()[0]

    assert result == 0


def test_multiple_genre_support(connection):
    result = connection.execute("""
        SELECT
            affinity_genre_count,
            affinity_seen_genre_count,
            affinity_support_sum,
            affinity_support_max

        FROM train_affinity_features

        WHERE userId = 1
            AND movieId = 4
    """).fetchone()

    assert result == (2, 2, 3, 2)


def test_genre_coverage(connection):
    result = connection.execute("""
        SELECT affinity_genre_coverage

        FROM train_affinity_features

        WHERE userId = 1
            AND movieId = 4
    """).fetchone()[0]

    assert result == pytest.approx(1.0)


def test_smoothed_rating(connection):
    result = connection.execute("""
        SELECT affinity_rating_mean

        FROM train_affinity_features

        WHERE userId = 1
            AND movieId = 4
    """).fetchone()[0]

    user_mean = 4.0

    action = (9.0 + 10.0 * user_mean) / 12.0

    sci_fi = (3.0 + 10.0 * user_mean) / 11.0

    expected = (action + sci_fi) / 2.0

    assert result == pytest.approx(expected)


def test_weighted_affinity(connection):
    result = connection.execute("""
        SELECT affinity_rating_weighted

        FROM train_affinity_features

        WHERE userId = 1
            AND movieId = 4
    """).fetchone()[0]

    action = 49.0 / 12.0
    sci_fi = 43.0 / 11.0

    expected = (2.0 * action + sci_fi) / 3.0

    assert result == pytest.approx(expected)


def test_smoothed_positive_ratio(connection):
    result = connection.execute("""
        SELECT affinity_positive_ratio

        FROM train_affinity_features

        WHERE userId = 1
            AND movieId = 4
    """).fetchone()[0]

    user_ratio = 2.0 / 3.0

    action = (2.0 + 10.0 * user_ratio) / 12.0

    sci_fi = (10.0 * user_ratio) / 11.0

    expected = (action + sci_fi) / 2.0

    assert result == pytest.approx(expected)


def test_unseen_genre_fallback(connection):
    result = connection.execute("""
        SELECT
            affinity_rating_mean,
            user_mean_rating,
            affinity_is_cold

        FROM train_affinity_features

        WHERE userId = 1
            AND movieId = 5
    """).fetchone()

    assert result[0] == pytest.approx(result[1])
    assert result[2] == 1


def test_missing_genre_fallback(connection):
    result = connection.execute("""
        SELECT
            affinity_genre_count,
            affinity_support_sum,
            affinity_genre_coverage,
            affinity_rating_mean,
            user_mean_rating,
            affinity_is_cold

        FROM train_affinity_features

        WHERE userId = 1
            AND movieId = 6
    """).fetchone()

    assert result[:3] == (0, 0, 0.0)
    assert result[3] == pytest.approx(result[4])
    assert result[5] == 1


def test_frozen_training_snapshot(connection):
    result = connection.execute("""
        SELECT
            affinity_support_sum,
            affinity_seen_genre_count

        FROM validation_affinity_features

        WHERE userId = 1
            AND movieId = 7
    """).fetchone()

    assert result == (5, 2)


def test_cold_user(connection):
    result = connection.execute("""
        SELECT
            affinity_support_sum,
            affinity_is_cold

        FROM validation_affinity_features

        WHERE userId = 3
            AND movieId = 8
    """).fetchone()

    assert result == (0, 1)


def test_test_excludes_validation_history(connection):
    result = connection.execute("""
        SELECT
            affinity_support_sum,
            affinity_is_cold

        FROM test_affinity_features

        WHERE userId = 3
            AND movieId = 11
    """).fetchone()

    assert result == (0, 1)


@pytest.mark.parametrize(
    ("partition", "expected"),
    [
        ("train", 7),
        ("validation", 3),
        ("test", 2),
    ],
)
def test_record_conservation(
    connection,
    partition,
    expected,
):
    count = connection.execute(f"""
        SELECT COUNT(*)
        FROM {partition}_affinity_features
    """).fetchone()[0]

    assert count == expected


@pytest.mark.parametrize(
    "partition",
    ["train", "validation", "test"],
)
def test_no_null_affinity_features(
    connection,
    partition,
):
    condition = " OR ".join(f"{name} IS NULL" for name in AFFINITY_FEATURES)

    count = connection.execute(f"""
        SELECT COUNT(*)

        FROM {partition}_affinity_features

        WHERE {condition}
    """).fetchone()[0]

    assert count == 0


@pytest.mark.parametrize(
    "partition",
    ["train", "validation", "test"],
)
def test_affinity_ranges(connection, partition):
    count = connection.execute(f"""
        SELECT COUNT(*)

        FROM {partition}_affinity_features

        WHERE affinity_rating_mean NOT BETWEEN 0.5 AND 5.0

            OR affinity_rating_weighted
                NOT BETWEEN 0.5 AND 5.0

            OR affinity_positive_ratio
                NOT BETWEEN 0.0 AND 1.0

            OR affinity_genre_coverage
                NOT BETWEEN 0.0 AND 1.0

            OR affinity_support_sum < 0

            OR affinity_rating_std < 0

            OR affinity_seen_genre_count
                + affinity_unseen_genre_count
                != affinity_genre_count
    """).fetchone()[0]

    assert count == 0


def test_target_preservation(connection):
    count = connection.execute("""
        SELECT COUNT(*)

        FROM train_split s

        ANTI JOIN train_affinity_features a

            ON s.userId = a.userId
            AND s.movieId = a.movieId
            AND s.timestamp = a.timestamp
            AND s.rating = a.rating
            AND s.liked = a.liked
            AND s.relevance = a.relevance
    """).fetchone()[0]

    assert count == 0


def test_invalid_partition(
    connection,
    feature_config,
):
    with pytest.raises(
        ValueError,
        match="Invalid affinity partition",
    ):
        build_affinity_features(
            connection,
            "unknown",
            feature_config["genre_affinity"],
        )


def test_temporal_overlap_rejected(connection):
    connection.execute("""
        UPDATE validation_split
        SET timestamp = 100
    """)

    with pytest.raises(
        ValueError,
        match="Invalid temporal",
    ):
        build_evaluation_genre_history(
            connection,
            "validation",
        )


def test_current_rating_mutation_invariance(connection):
    columns = ", ".join(AFFINITY_FEATURES)

    query = f"""
        SELECT {columns}

        FROM train_affinity_features

        WHERE userId = 1
            AND movieId = 4
    """

    before = connection.execute(query).fetchone()

    connection.execute("""
        UPDATE train_split

        SET rating = 0.5,
            liked = 0,
            relevance = 0

        WHERE userId = 1
            AND movieId = 4
    """)

    after = connection.execute(query).fetchone()

    assert after == pytest.approx(before)


def test_future_rating_mutation_invariance(connection):
    columns = ", ".join(AFFINITY_FEATURES)

    query = f"""
        SELECT {columns}

        FROM train_affinity_features

        WHERE userId = 1
            AND movieId = 4
    """

    before = connection.execute(query).fetchone()

    connection.execute("""
        UPDATE train_split

        SET rating = 5.0,
            liked = 1,
            relevance = 3

        WHERE userId = 1
            AND movieId = 5
    """)

    after = connection.execute(query).fetchone()

    assert after == pytest.approx(before)
