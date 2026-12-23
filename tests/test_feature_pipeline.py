"""Integration tests for the unified feature pipeline."""

import duckdb
import pytest

from src.features.affinity import build_all_affinity_features
from src.features.build import build_feature_partitions
from src.features.content import GENRES, build_all_content_features
from src.features.history import INTERACTION_COLUMNS, build_all_history_features
from src.features.validate import (
    OUTPUT_COLUMNS,
    PARTITIONS,
    validate_feature_partition,
    validate_split_boundaries,
)


@pytest.fixture
def feature_config():
    return {
        "history": {
            "enabled": True,
            "training_strategy": "expanding_window",
            "evaluation_strategy": "frozen_training",
            "exclude_current_timestamp": True,
            "positive_rating_threshold": 4.0,
            "seconds_per_day": 86400,
            "fallback": {
                "initial_mean_rating": 2.75,
                "initial_positive_ratio": 0.5,
                "initial_rating_std": 0.0,
                "missing_recency_days": -1.0,
            },
        },
        "content": {
            "enabled": True,
            "genres": list(GENRES),
            "release_year": {"minimum": 1870, "maximum": 2023, "missing_value": -1},
            "missing_genre_label": "(no genres listed)",
            "movie_age": {"missing_value": -1},
        },
        "genre_affinity": {
            "enabled": True,
            "training_strategy": "expanding_window",
            "evaluation_strategy": "frozen_training",
            "exclude_current_timestamp": True,
            "positive_rating_threshold": 4.0,
            "smoothing": {"rating_alpha": 10.0, "positive_ratio_alpha": 10.0},
            "fallback": {
                "missing_genre_coverage": 0.0,
                "missing_genre_support": 0,
                "missing_genre_std": 0.0,
            },
        },
        "optimization": {
            "enabled": True,
            "batching": {
                "user_buckets": 4,
                "movie_buckets": 4,
                "affinity_user_buckets": 8,
            },
            "storage": {"compression": "zstd"},
            "resources": {"minimum_free_disk_gib": 0.01},
            "affinity": {"partition_content": False, "single_validation": True},
        },
    }


@pytest.fixture
def connection():
    """Simultaneous timestamps, shared movies, cold users and missing genres."""
    with duckdb.connect() as con:
        con.execute("SET threads=2")
        con.execute("""
            CREATE TEMP TABLE movies (movieId INTEGER, title VARCHAR, genres VARCHAR)
        """)
        con.executemany(
            "INSERT INTO movies VALUES (?, ?, ?)",
            [
                (10, "Alpha (1990)", "Action|Comedy"),
                (20, "Beta (1995)", "Comedy"),
                (30, "Gamma", "(no genres listed)"),
                (40, "Future (2005)", "Drama"),
            ],
        )
        inputs = {
            "train": [
                (1, 10, 5.0, 1000000000),
                (2, 10, 3.0, 1000000000),
                (1, 20, 4.0, 1000000100),
                (1, 30, 3.5, 1000000100),
                (2, 20, 4.5, 1000000200),
                (1, 10, 2.5, 1000000300),
            ],
            "validation": [
                (1, 40, 5.0, 1000000400),
                (3, 20, 4.0, 1000000400),
                (2, 30, 3.0, 1000000500),
            ],
            "test": [
                (1, 20, 3.5, 1000000600),
                (3, 40, 4.0, 1000000700),
            ],
        }
        for partition, rows in inputs.items():
            con.execute(f"""
                CREATE TEMP TABLE {partition}_split (
                    userId INTEGER, movieId INTEGER, rating DOUBLE,
                    timestamp BIGINT, liked UTINYINT, relevance INTEGER
                )
            """)
            records = [
                (
                    user,
                    movie,
                    rating,
                    timestamp,
                    int(rating >= 4.0),
                    3
                    if rating >= 4.5
                    else 2
                    if rating >= 4.0
                    else 1
                    if rating >= 3.0
                    else 0,
                )
                for user, movie, rating, timestamp in rows
            ]
            con.executemany(
                f"INSERT INTO {partition}_split VALUES (?, ?, ?, ?, ?, ?)",
                records,
            )
        yield con


def build_reference(connection, config):
    build_all_history_features(connection, config["history"])
    build_all_content_features(connection, config["content"])
    build_all_affinity_features(connection, config["genre_affinity"])


@pytest.mark.parametrize("partition_content", [False, True])
def test_unified_pipeline_against_reference(
    connection, feature_config, tmp_path, partition_content
):
    """Both production strategies agree across all three temporal partitions."""
    build_reference(connection, feature_config)
    expected = {
        part: connection.execute(f"""
            SELECT * FROM {part}_affinity_features ORDER BY userId, movieId, timestamp
        """).fetchall()
        for part in PARTITIONS
    }
    feature_config["optimization"]["affinity"]["partition_content"] = partition_content
    output = tmp_path / "output"
    report = build_feature_partitions(
        connection,
        feature_config,
        output,
        tmp_path / "work",
        validation_buckets=4,
    )
    assert report["status"] == "passed"
    assert report["total_rows"] == 11
    assert report["total_columns"] == len(OUTPUT_COLUMNS) == 70
    assert len(report["feature_columns"]) == 64
    assert len(report["partition_reports"]["train"]["files"]) == 8
    for part, reference in expected.items():
        result = report["partition_reports"][part]
        assert result["status"] == "passed"
        assert result["rows"] == len(reference)
        assert result["original_value_mismatches"] == 0
        paths = [str(output / file) for file in result["files"]]
        actual = connection.execute(
            """
            SELECT * FROM read_parquet(?) ORDER BY userId, movieId, timestamp
        """,
            [paths],
        ).fetchall()
        assert len(actual) == len(reference)
        for observed_row, expected_row in zip(actual, reference, strict=True):
            assert (
                observed_row[: len(INTERACTION_COLUMNS)]
                == expected_row[: len(INTERACTION_COLUMNS)]
            )
            for observed, original in zip(
                observed_row[len(INTERACTION_COLUMNS) :],
                expected_row[len(INTERACTION_COLUMNS) :],
                strict=True,
            ):
                if isinstance(original, int):
                    assert observed == original
                else:
                    assert observed == pytest.approx(original, rel=1e-8, abs=1e-8)
    assert not list(output.rglob("*.tmp.parquet"))


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            "UPDATE invalid_features SET affinity_rating_mean = NULL",
            "null or non-finite",
        ),
        ("UPDATE invalid_features SET rating = 0.5", "original values changed"),
        (
            "UPDATE invalid_features SET global_rating_count = global_rating_count + 1",
            "global historical count mismatch",
        ),
        (
            "ALTER TABLE invalid_features DROP COLUMN genre_action",
            "unexpected feature schema",
        ),
        ("DELETE FROM invalid_features WHERE userId = 1", "row conservation failed"),
        (
            "UPDATE invalid_features SET userId=99 WHERE userId=1",
            "row conservation failed|missing interaction keys",
        ),
    ],
)
def test_partition_validation_rejects_invalid_outputs(
    connection, feature_config, mutation, message
):
    build_reference(connection, feature_config)
    connection.execute("""
        CREATE TEMP TABLE invalid_features AS SELECT * FROM train_affinity_features
    """)
    connection.execute(mutation)
    with pytest.raises(RuntimeError, match=message):
        validate_feature_partition(
            connection, "train", "invalid_features", validation_buckets=1
        )


def test_duplicate_keys_rejected(connection, feature_config):
    build_reference(connection, feature_config)
    connection.execute("""
        CREATE TEMP TABLE invalid_features AS SELECT * FROM train_affinity_features
    """)
    connection.execute("""
        UPDATE invalid_features SET userId=1
        WHERE userId=2 AND movieId=10 AND timestamp=1000000000
    """)
    with pytest.raises(RuntimeError, match="duplicate or null"):
        validate_feature_partition(
            connection, "train", "invalid_features", validation_buckets=1
        )


def test_overlapping_splits_rejected(connection):
    connection.execute("UPDATE validation_split SET timestamp = 1000000000")
    with pytest.raises(RuntimeError, match="overlapping chronological splits"):
        validate_split_boundaries(connection)
