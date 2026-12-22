"""Tests for optimized point-in-time historical computations."""

import duckdb
import pytest

from src.features.history import (
    build_training_history,
    load_feature_config,
)
from src.features.optimized_history import (
    build_entity_history,
    build_global_timestamp_history,
)


@pytest.fixture
def history_config():
    return load_feature_config()["history"]


@pytest.fixture
def connection():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE train_split (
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

        yield con


def test_global_timestamp_count(
    connection,
    history_config,
):
    build_global_timestamp_history(
        connection,
        history_config,
    )

    count = connection.execute("""
        SELECT COUNT(*)
        FROM global_timestamp_history
    """).fetchone()[0]

    assert count == 4


def test_initial_global_history(
    connection,
    history_config,
):
    build_global_timestamp_history(
        connection,
        history_config,
    )

    result = connection.execute("""
        SELECT
            global_rating_count,
            global_mean_rating,
            global_positive_ratio

        FROM global_timestamp_history

        WHERE timestamp = 100
    """).fetchone()

    assert result == (0, None, None)


def test_global_same_timestamp_exclusion(
    connection,
    history_config,
):
    build_global_timestamp_history(
        connection,
        history_config,
    )

    result = connection.execute("""
        SELECT
            global_rating_count,
            global_mean_rating,
            global_positive_ratio

        FROM global_timestamp_history

        WHERE timestamp = 200
    """).fetchone()

    assert result == (1, 5.0, 1.0)


def test_global_cumulative_statistics(
    connection,
    history_config,
):
    build_global_timestamp_history(
        connection,
        history_config,
    )

    result = connection.execute("""
        SELECT
            global_rating_count,
            global_mean_rating,
            global_positive_ratio

        FROM global_timestamp_history

        WHERE timestamp = 300
    """).fetchone()

    assert result == pytest.approx((4, 3.5, 0.5))


def test_global_reference_equivalence(
    connection,
    history_config,
):
    build_training_history(
        connection,
        history_config,
    )

    build_global_timestamp_history(
        connection,
        history_config,
    )

    fallback = history_config["fallback"]

    mean = fallback["initial_mean_rating"]
    ratio = fallback["initial_positive_ratio"]

    mismatches = connection.execute(f"""
        SELECT COUNT(*)

        FROM train_history_features r

        INNER JOIN global_timestamp_history o
            USING (timestamp)

        WHERE r.global_rating_count
                != o.global_rating_count

            OR ABS(
                r.global_mean_rating
                - COALESCE(
                    o.global_mean_rating,
                    {mean}
                )
            ) > 1e-8

            OR ABS(
                r.global_positive_ratio
                - COALESCE(
                    o.global_positive_ratio,
                    {ratio}
                )
            ) > 1e-8
    """).fetchone()[0]

    assert mismatches == 0


@pytest.mark.parametrize(
    "entity",
    ["user", "movie"],
)
def test_entity_bucket_conservation(
    connection,
    history_config,
    entity,
):
    n_buckets = 4

    keys = []

    for bucket in range(n_buckets):
        build_entity_history(
            connection,
            entity,
            history_config,
            bucket,
            n_buckets,
        )

        keys.extend(
            connection.execute(f"""
                SELECT
                    userId,
                    movieId,
                    timestamp

                FROM {entity}_history_batch
            """).fetchall()
        )

    expected = connection.execute("""
        SELECT
            userId,
            movieId,
            timestamp

        FROM train_split
    """).fetchall()

    assert sorted(keys) == sorted(expected)


@pytest.mark.parametrize(
    "entity",
    ["user", "movie"],
)
def test_entity_reference_equivalence(
    connection,
    history_config,
    entity,
):
    build_training_history(
        connection,
        history_config,
    )

    n_buckets = 4

    for bucket in range(n_buckets):
        build_entity_history(
            connection,
            entity,
            history_config,
            bucket,
            n_buckets,
        )

        mismatches = connection.execute(f"""
            SELECT COUNT(*)

            FROM {entity}_history_batch o

            INNER JOIN train_history_features r

                USING (
                    userId,
                    movieId,
                    timestamp
                )

            WHERE o.{entity}_rating_count
                    != r.{entity}_rating_count

                OR (
                    o.{entity}_rating_count > 0

                    AND (
                        ABS(
                            o.{entity}_mean_rating
                            - r.{entity}_mean_rating
                        ) > 1e-8

                        OR ABS(
                            o.{entity}_rating_std
                            - r.{entity}_rating_std
                        ) > 1e-8

                        OR ABS(
                            o.{entity}_min_rating
                            - r.{entity}_min_rating
                        ) > 1e-8

                        OR ABS(
                            o.{entity}_max_rating
                            - r.{entity}_max_rating
                        ) > 1e-8

                        OR ABS(
                            o.{entity}_positive_ratio
                            - r.{entity}_positive_ratio
                        ) > 1e-8
                    )
                )
        """).fetchone()[0]

        assert mismatches == 0


def test_invalid_entity(
    connection,
    history_config,
):
    with pytest.raises(
        ValueError,
        match="Invalid historical entity",
    ):
        build_entity_history(
            connection,
            "unknown",
            history_config,
            0,
            4,
        )


@pytest.mark.parametrize(
    ("bucket", "n_buckets"),
    [
        (-1, 4),
        (4, 4),
        (0, 0),
    ],
)
def test_invalid_bucket(
    connection,
    history_config,
    bucket,
    n_buckets,
):
    with pytest.raises(
        ValueError,
        match="Invalid bucket configuration",
    ):
        build_entity_history(
            connection,
            "user",
            history_config,
            bucket,
            n_buckets,
        )


def test_global_current_rating_mutation(
    connection,
    history_config,
):
    build_global_timestamp_history(
        connection,
        history_config,
    )

    query = """
        SELECT
            global_rating_count,
            global_mean_rating,
            global_positive_ratio

        FROM global_timestamp_history

        WHERE timestamp = 200
    """

    before = connection.execute(query).fetchone()

    connection.execute("""
        UPDATE train_split

        SET rating = 0.5

        WHERE timestamp = 200
    """)

    build_global_timestamp_history(
        connection,
        history_config,
    )

    after = connection.execute(query).fetchone()

    assert after == pytest.approx(before)


@pytest.mark.parametrize(
    "n_buckets",
    [1, 2, 4],
)
def test_materialized_history_equivalence(
    connection,
    history_config,
    tmp_path,
    n_buckets,
):
    from src.features.history import (
        HISTORICAL_FEATURES,
        INTERACTION_COLUMNS,
    )
    from src.features.optimized_history import (
        materialize_training_history,
        register_materialized_history,
    )

    optimization_config = {
        "batching": {
            "user_buckets": n_buckets,
            "movie_buckets": n_buckets,
        },
        "storage": {
            "compression": "zstd",
        },
        "resources": {
            "minimum_free_disk_gib": 0.0,
        },
    }

    build_training_history(
        connection,
        history_config,
    )

    records = materialize_training_history(
        connection,
        history_config,
        optimization_config,
        tmp_path,
    )

    assert len(records) == (1 + 2 * n_buckets)

    register_materialized_history(
        connection,
        history_config,
        tmp_path,
    )

    columns = ", ".join(INTERACTION_COLUMNS + HISTORICAL_FEATURES)

    expected = connection.execute(f"""
        SELECT {columns}
        FROM train_history_features
        ORDER BY userId, movieId, timestamp
    """).fetchall()

    observed = connection.execute(f"""
        SELECT {columns}
        FROM optimized_train_history_features
        ORDER BY userId, movieId, timestamp
    """).fetchall()

    assert len(expected) == len(observed)

    for reference, optimized in zip(
        expected,
        observed,
        strict=True,
    ):
        assert reference[:6] == optimized[:6]

        assert optimized[6:] == pytest.approx(
            reference[6:],
            rel=1e-8,
            abs=1e-8,
        )
