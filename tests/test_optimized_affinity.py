"""Tests for scalable personalized genre history computation."""

import duckdb
import pytest

from src.features.affinity import (
    AFFINITY_FEATURES,
    build_affinity_features,
    build_training_genre_history,
)
from src.features.optimized_affinity import (
    GENRE_HISTORY_COLUMNS,
    build_training_affinity_batch,
    build_training_content_batch,
    build_training_genre_history_batch,
    export_affinity_batch,
    summarize_genre_history_batch,
    validate_affinity_batch,
    validate_bucket,
)


@pytest.fixture
def affinity_config():
    """Return a valid genre affinity configuration."""

    return {
        "enabled": True,
        "training_strategy": "expanding_window",
        "evaluation_strategy": "frozen_training",
        "exclude_current_timestamp": True,
        "positive_rating_threshold": 4.0,
        "smoothing": {
            "rating_alpha": 10.0,
            "positive_ratio_alpha": 10.0,
        },
        "fallback": {
            "missing_genre_coverage": 0.0,
            "missing_genre_support": 0,
            "missing_genre_std": 0.0,
        },
    }


@pytest.fixture
def connection():
    """Create deterministic interactions and movie genres."""

    con = duckdb.connect()

    con.execute("""
        CREATE TABLE train_split (
            userId INTEGER,
            movieId INTEGER,
            rating DOUBLE,
            timestamp BIGINT
        )
    """)

    con.executemany(
        "INSERT INTO train_split VALUES (?, ?, ?, ?)",
        [
            (1, 10, 5.0, 100),
            (1, 20, 3.0, 200),
            (1, 30, 4.0, 200),
            (1, 40, 4.5, 300),
            (1, 50, 2.0, 400),
            (1, 60, 3.5, 500),
            (2, 10, 2.0, 100),
            (2, 20, 4.0, 200),
            (2, 40, 5.0, 300),
            (3, 30, 4.0, 100),
            (3, 50, 5.0, 200),
        ],
    )

    con.execute("""
        CREATE TABLE movie_genre_bridge (
            movieId INTEGER,
            genre_id UTINYINT
        )
    """)

    con.executemany(
        "INSERT INTO movie_genre_bridge VALUES (?, ?)",
        [
            (10, 0),
            (10, 1),
            (20, 0),
            (30, 0),
            (30, 2),
            (40, 0),
            (40, 1),
            (50, 2),
        ],
    )

    yield con

    con.close()


def fetch_batch_rows(connection):
    """Return genre history rows in deterministic order."""

    return connection.execute("""
        SELECT *
        FROM train_genre_history_batch

        ORDER BY
            userId,
            movieId,
            timestamp,
            genre_id
    """).fetchall()


@pytest.mark.parametrize(
    ("bucket", "n_buckets"),
    [
        (0, 1),
        (0, 4),
        (3, 4),
        (63, 64),
    ],
)
def test_valid_bucket(bucket, n_buckets):
    validate_bucket(bucket, n_buckets)


@pytest.mark.parametrize(
    ("bucket", "n_buckets"),
    [
        (-1, 4),
        (4, 4),
        (0, 0),
        (0, -1),
        (0.5, 4),
        (0, 4.5),
        (True, 4),
        (0, True),
    ],
)
def test_invalid_bucket(bucket, n_buckets):
    with pytest.raises(ValueError):
        validate_bucket(bucket, n_buckets)


def test_output_schema(connection, affinity_config):
    build_training_genre_history_batch(
        connection,
        affinity_config,
        bucket=0,
        n_buckets=1,
    )

    columns = connection.execute("""
        DESCRIBE train_genre_history_batch
    """).fetchall()

    assert tuple(column[0] for column in columns) == GENRE_HISTORY_COLUMNS


def test_initial_genre_history(connection, affinity_config):
    build_training_genre_history_batch(
        connection,
        affinity_config,
        bucket=0,
        n_buckets=1,
    )

    result = connection.execute("""
        SELECT
            genre_rating_count,
            genre_rating_sum,
            genre_positive_count

        FROM train_genre_history_batch

        WHERE userId = 1
            AND movieId = 10
            AND genre_id = 0
    """).fetchone()

    assert result == (0, None, None)


def test_same_timestamp_exclusion(
    connection,
    affinity_config,
):
    build_training_genre_history_batch(
        connection,
        affinity_config,
        bucket=0,
        n_buckets=1,
    )

    rows = connection.execute("""
        SELECT
            movieId,
            genre_rating_count,
            genre_rating_sum,
            genre_positive_count

        FROM train_genre_history_batch

        WHERE userId = 1
            AND timestamp = 200
            AND genre_id = 0

        ORDER BY movieId
    """).fetchall()

    assert rows == [
        (20, 1, 5.0, 1),
        (30, 1, 5.0, 1),
    ]


def test_historical_genre_statistics(
    connection,
    affinity_config,
):
    build_training_genre_history_batch(
        connection,
        affinity_config,
        bucket=0,
        n_buckets=1,
    )

    result = connection.execute("""
        SELECT
            genre_rating_count,
            genre_rating_sum,
            genre_positive_count

        FROM train_genre_history_batch

        WHERE userId = 1
            AND movieId = 40
            AND genre_id = 0
    """).fetchone()

    assert result == (3, 12.0, 2)


def test_genre_specific_history(
    connection,
    affinity_config,
):
    build_training_genre_history_batch(
        connection,
        affinity_config,
        bucket=0,
        n_buckets=1,
    )

    result = connection.execute("""
        SELECT
            genre_rating_count,
            genre_rating_sum,
            genre_positive_count

        FROM train_genre_history_batch

        WHERE userId = 1
            AND movieId = 40
            AND genre_id = 1
    """).fetchone()

    assert result == (1, 5.0, 1)


def test_user_isolation(connection, affinity_config):
    build_training_genre_history_batch(
        connection,
        affinity_config,
        bucket=0,
        n_buckets=1,
    )

    result = connection.execute("""
        SELECT
            genre_rating_count,
            genre_rating_sum,
            genre_positive_count

        FROM train_genre_history_batch

        WHERE userId = 2
            AND movieId = 20
            AND genre_id = 0
    """).fetchone()

    assert result == (1, 2.0, 0)


def test_missing_genre_exclusion(
    connection,
    affinity_config,
):
    build_training_genre_history_batch(
        connection,
        affinity_config,
        bucket=0,
        n_buckets=1,
    )

    count = connection.execute("""
        SELECT COUNT(*)
        FROM train_genre_history_batch
        WHERE movieId = 60
    """).fetchone()[0]

    assert count == 0


@pytest.mark.parametrize("n_buckets", [1, 2, 4, 8])
def test_bucket_reference_equivalence(
    connection,
    affinity_config,
    n_buckets,
):
    build_training_genre_history(
        connection,
        affinity_config,
    )

    reference_rows = connection.execute("""
        SELECT *
        FROM train_genre_history

        ORDER BY
            userId,
            movieId,
            timestamp,
            genre_id
    """).fetchall()

    optimized_rows = []

    for bucket in range(n_buckets):
        build_training_genre_history_batch(
            connection,
            affinity_config,
            bucket,
            n_buckets,
        )

        optimized_rows.extend(fetch_batch_rows(connection))

    optimized_rows.sort(key=lambda row: row[:4])

    assert optimized_rows == reference_rows


@pytest.mark.parametrize("n_buckets", [2, 4, 8])
def test_entity_preserving_partitioning(
    connection,
    affinity_config,
    n_buckets,
):
    user_assignments = {}

    for bucket in range(n_buckets):
        build_training_genre_history_batch(
            connection,
            affinity_config,
            bucket,
            n_buckets,
        )

        users = connection.execute("""
            SELECT DISTINCT userId
            FROM train_genre_history_batch
        """).fetchall()

        for (user_id,) in users:
            assert user_id not in user_assignments

            user_assignments[user_id] = bucket

    assert set(user_assignments) == {1, 2, 3}


def test_empty_bucket(connection, affinity_config):
    connection.execute("DELETE FROM train_split")

    build_training_genre_history_batch(
        connection,
        affinity_config,
        bucket=0,
        n_buckets=1,
    )

    summary = summarize_genre_history_batch(connection)

    assert summary["expanded_rows"] == 0
    assert summary["unique_users"] == 0
    assert summary["maximum_history_count"] == 0


def test_batch_summary(connection, affinity_config):
    build_training_genre_history_batch(
        connection,
        affinity_config,
        bucket=0,
        n_buckets=1,
    )

    summary = summarize_genre_history_batch(connection)

    assert summary["expanded_rows"] == 16
    assert summary["unique_users"] == 3
    assert summary["unique_movies"] == 5
    assert summary["unique_genres"] == 3
    assert summary["maximum_history_count"] == 3


def test_current_rating_mutation_invariance(
    connection,
    affinity_config,
):
    build_training_genre_history_batch(
        connection,
        affinity_config,
        bucket=0,
        n_buckets=1,
    )

    query = """
        SELECT *
        FROM train_genre_history_batch

        WHERE userId = 1
            AND timestamp <= 200

        ORDER BY movieId, genre_id
    """

    original = connection.execute(query).fetchall()

    connection.execute("""
        UPDATE train_split
        SET rating = 0.5

        WHERE userId = 1
            AND movieId = 20
    """)

    build_training_genre_history_batch(
        connection,
        affinity_config,
        bucket=0,
        n_buckets=1,
    )

    modified = connection.execute(query).fetchall()

    assert modified == original


def test_future_rating_mutation_invariance(
    connection,
    affinity_config,
):
    build_training_genre_history_batch(
        connection,
        affinity_config,
        bucket=0,
        n_buckets=1,
    )

    query = """
        SELECT *
        FROM train_genre_history_batch

        WHERE timestamp < 400

        ORDER BY userId, movieId, genre_id
    """

    original = connection.execute(query).fetchall()

    connection.execute("""
        UPDATE train_split
        SET rating = 5.0
        WHERE timestamp >= 400
    """)

    build_training_genre_history_batch(
        connection,
        affinity_config,
        bucket=0,
        n_buckets=1,
    )

    modified = connection.execute(query).fetchall()

    assert modified == original


@pytest.fixture
def content_connection(connection):
    connection.execute("""
        CREATE TABLE train_content_features AS
        SELECT *, CAST(rating >= 4 AS UTINYINT) AS liked,
            CASE WHEN rating >= 4.5 THEN 3 WHEN rating >= 4 THEN 2
                 WHEN rating >= 3 THEN 1 ELSE 0 END AS relevance,
            COALESCE(AVG(rating) OVER w, 2.75) AS user_mean_rating,
            COALESCE(AVG(CAST(rating >= 4 AS DOUBLE)) OVER w, 0.5) AS user_positive_ratio
        FROM train_split
        WINDOW w AS (PARTITION BY userId ORDER BY timestamp
            RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
    """)
    return connection


@pytest.fixture
def batch(content_connection, affinity_config):
    build_training_affinity_batch(content_connection, affinity_config, 0, 1)
    return content_connection


def test_content_batch_conservation(content_connection):
    total = 0
    for bucket in range(4):
        build_training_content_batch(content_connection, bucket, 4)
        total += content_connection.execute(
            "SELECT COUNT(*) FROM train_content_batch"
        ).fetchone()[0]
    assert total == 11


def test_affinity_batch_schema(batch):
    assert (
        tuple(c[0] for c in batch.execute("DESCRIBE train_affinity_batch").fetchall())[
            -15:
        ]
        == AFFINITY_FEATURES
    )


def test_affinity_record_conservation(batch):
    assert (
        batch.execute("SELECT COUNT(*) FROM train_affinity_batch").fetchone()[0] == 11
    )


def test_affinity_missing_genre_fallback(batch):
    row = batch.execute("""
        SELECT affinity_genre_count, affinity_genre_coverage,
            affinity_support_sum, affinity_rating_std, affinity_is_cold,
            affinity_rating_mean, user_mean_rating
        FROM train_affinity_batch WHERE movieId = 60
    """).fetchone()
    assert row[:5] == (0, 0.0, 0, 0.0, 1)
    assert row[5] == row[6]


def test_affinity_target_preservation(batch):
    columns = "userId, movieId, timestamp, rating, liked, relevance"
    assert (
        batch.execute(
            f"SELECT {columns} FROM train_content_features ORDER BY 1,2,3"
        ).fetchall()
        == batch.execute(
            f"SELECT {columns} FROM train_affinity_batch ORDER BY 1,2,3"
        ).fetchall()
    )


@pytest.mark.parametrize("n_buckets", [1, 2, 4, 8])
def test_affinity_reference_equivalence(content_connection, affinity_config, n_buckets):
    con = content_connection
    build_training_genre_history(con, affinity_config)
    build_affinity_features(con, "train", affinity_config)
    reference = con.execute(
        "SELECT * FROM train_affinity_features ORDER BY userId, movieId, timestamp"
    ).fetchall()
    optimized = []
    for bucket in range(n_buckets):
        build_training_affinity_batch(con, affinity_config, bucket, n_buckets)
        optimized.extend(con.execute("SELECT * FROM train_affinity_batch").fetchall())
    optimized.sort(key=lambda row: (row[0], row[1], row[3]))
    assert len(optimized) == len(reference)
    for expected, observed in zip(reference, optimized, strict=True):
        assert observed[:-15] == expected[:-15]
        assert observed[-15:] == pytest.approx(expected[-15:], rel=1e-8, abs=1e-8)


def test_affinity_empty_batch(content_connection, affinity_config):
    content_connection.execute("DELETE FROM train_split")
    content_connection.execute("DELETE FROM train_content_features")
    build_training_affinity_batch(content_connection, affinity_config, 0, 1)
    assert (
        content_connection.execute(
            "SELECT COUNT(*) FROM train_affinity_batch"
        ).fetchone()[0]
        == 0
    )


def test_affinity_duplicate_detection(batch):
    batch.execute(
        "INSERT INTO train_affinity_batch SELECT * FROM train_affinity_batch LIMIT 1"
    )
    with pytest.raises(RuntimeError):
        validate_affinity_batch(batch)


def test_affinity_nonfinite_detection(batch):
    batch.execute("UPDATE train_affinity_batch SET affinity_rating_mean = NULL")
    with pytest.raises(RuntimeError, match="Null or non-finite"):
        validate_affinity_batch(batch)


def test_affinity_parquet_export(batch, tmp_path):
    destination = tmp_path / "bucket_0000.parquet"
    result = export_affinity_batch(batch, destination)
    assert destination.exists()
    assert result["row_count"] == 11
    assert result["size_bytes"] > 0
    assert not destination.with_suffix(".tmp.parquet").exists()
    assert (
        batch.execute(
            "SELECT * FROM train_affinity_batch ORDER BY userId, movieId, timestamp"
        ).fetchall()
        == batch.execute(
            "SELECT * FROM read_parquet(?) ORDER BY userId, movieId, timestamp",
            [str(destination)],
        ).fetchall()
    )


def test_affinity_invalid_compression(content_connection, tmp_path):
    with pytest.raises(ValueError):
        export_affinity_batch(
            content_connection, tmp_path / "bucket.parquet", compression="invalid"
        )


def test_affinity_invalid_destination(content_connection, tmp_path):
    with pytest.raises(ValueError):
        export_affinity_batch(content_connection, tmp_path / "bucket.csv")
