"""Unit tests for chronological data splitting."""

import duckdb
import pytest

from src.data.split import (
    build_split_views,
    determine_boundaries,
    export_partitions,
    register_split_files,
    summarize_cold_start,
    summarize_partitions,
    summarize_targets,
    timestamp_to_iso,
    validate_ratios,
    validate_splits,
)

RATIOS = {
    "train": 0.6,
    "validation": 0.2,
    "test": 0.2,
}


@pytest.fixture
def connection():
    """Create a controlled chronological dataset."""

    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE ratings (
                userId INTEGER,
                movieId INTEGER,
                rating FLOAT,
                timestamp BIGINT
            )
        """)

        con.execute("""
            INSERT INTO ratings VALUES
                (1, 10, 5.0, 100),
                (1, 20, 4.0, 200),
                (2, 10, 3.0, 300),
                (2, 20, 4.5, 400),
                (3, 10, 2.0, 500),
                (3, 20, 5.0, 600),
                (4, 10, 4.0, 700),
                (1, 30, 3.5, 800),
                (4, 40, 5.0, 900),
                (2, 30, 2.5, 1000)
        """)

        yield con


@pytest.fixture
def split_connection(connection):
    """Create partition views for testing."""

    boundaries = determine_boundaries(
        connection,
        RATIOS,
    )

    build_split_views(
        connection,
        boundaries,
        positive_threshold=4.0,
    )

    return connection


def test_valid_ratios():
    validate_ratios(RATIOS)


def test_invalid_ratio_sum():
    with pytest.raises(ValueError):
        validate_ratios(
            {
                "train": 0.8,
                "validation": 0.2,
                "test": 0.2,
            }
        )


def test_invalid_negative_ratio():
    with pytest.raises(ValueError):
        validate_ratios(
            {
                "train": 0.8,
                "validation": 0.3,
                "test": -0.1,
            }
        )


def test_missing_partition():
    with pytest.raises(ValueError):
        validate_ratios(
            {
                "train": 0.8,
                "test": 0.2,
            }
        )


def test_determine_boundaries(connection):
    boundaries = determine_boundaries(
        connection,
        RATIOS,
    )

    assert boundaries["first_timestamp"] == 100
    assert boundaries["train_end"] == 600
    assert boundaries["validation_end"] == 800
    assert boundaries["last_timestamp"] == 1000


def test_partition_counts(split_connection):
    summary = summarize_partitions(split_connection).set_index("partition")

    assert summary.loc["train", "n_ratings"] == 6

    assert summary.loc["validation", "n_ratings"] == 2

    assert summary.loc["test", "n_ratings"] == 2


def test_temporal_order(split_connection):
    summary = summarize_partitions(split_connection).set_index("partition")

    assert (
        summary.loc["train", "max_timestamp"]
        < summary.loc["validation", "min_timestamp"]
    )

    assert (
        summary.loc["validation", "max_timestamp"]
        < summary.loc["test", "min_timestamp"]
    )


def test_timestamp_groups_preserved(connection):
    connection.execute("""
        UPDATE ratings
        SET timestamp = 600
        WHERE timestamp = 700
    """)

    boundaries = determine_boundaries(
        connection,
        RATIOS,
    )

    build_split_views(
        connection,
        boundaries,
        4.0,
    )

    train_count = connection.execute("""
        SELECT COUNT(*)
        FROM train_split
        WHERE timestamp = 600
    """).fetchone()[0]

    validation_count = connection.execute("""
        SELECT COUNT(*)
        FROM validation_split
        WHERE timestamp = 600
    """).fetchone()[0]

    assert train_count == 2
    assert validation_count == 0


def test_binary_target(split_connection):
    result = split_connection.execute("""
        SELECT rating, liked
        FROM train_split
        ORDER BY timestamp
    """).fetchall()

    for rating, liked in result:
        assert liked == int(rating >= 4.0)


def test_ranking_target(split_connection):
    result = split_connection.execute("""
        SELECT relevance
        FROM train_split
        ORDER BY timestamp
    """).fetchall()

    assert result == [
        (3,),
        (2,),
        (1,),
        (3,),
        (0,),
        (3,),
    ]


def test_record_conservation(split_connection):
    summary = summarize_partitions(split_connection)

    assert summary["n_ratings"].sum() == 10


def test_cold_start_categories(split_connection):
    result = summarize_cold_start(split_connection)

    validation = result[result["partition"] == "validation"]

    counts = dict(
        zip(
            validation["category"],
            validation["n_interactions"],
            strict=True,
        )
    )

    assert counts["cold_user"] == 1
    assert counts["cold_movie"] == 1


def test_double_cold_start(split_connection):
    result = summarize_cold_start(split_connection)

    test = result[result["partition"] == "test"]

    counts = dict(
        zip(
            test["category"],
            test["n_interactions"],
            strict=True,
        )
    )

    assert counts["double_cold_start"] == 1
    assert counts["cold_movie"] == 1


def test_target_summary(split_connection):
    result = summarize_targets(split_connection)

    assert result["n_interactions"].sum() == 10


def test_integrity_validation(split_connection):
    summary = summarize_partitions(split_connection)

    report = validate_splits(
        split_connection,
        summary,
    )

    assert report["status"] == "passed"
    assert report["failed_checks"] == 0
    assert report["duplicate_interactions"] == 0
    assert report["missing_records"] == 0


def test_duplicate_detection(split_connection):
    split_connection.execute("""
        CREATE OR REPLACE TEMP VIEW test_split AS
        SELECT *
        FROM train_split
    """)

    summary = summarize_partitions(split_connection)

    report = validate_splits(
        split_connection,
        summary,
    )

    assert report["status"] == "failed"

    assert not report["checks"]["unique_interactions"]


def test_export_partitions(
    split_connection,
    tmp_path,
):
    outputs = export_partitions(
        split_connection,
        tmp_path,
    )

    assert outputs["train"]["row_count"] == 6
    assert outputs["validation"]["row_count"] == 2
    assert outputs["test"]["row_count"] == 2

    for partition in ("train", "validation", "test"):
        path = tmp_path / f"{partition}.parquet"

        assert path.exists()
        assert len(outputs[partition]["sha256"]) == 64


def test_exported_partition_integrity(
    split_connection,
    tmp_path,
):
    export_partitions(
        split_connection,
        tmp_path,
    )

    register_split_files(
        split_connection,
        tmp_path,
    )

    summary = summarize_partitions(split_connection)

    report = validate_splits(
        split_connection,
        summary,
    )

    assert report["status"] == "passed"


def test_timestamp_conversion():
    assert timestamp_to_iso(0) == ("1970-01-01T00:00:00+00:00")


def test_empty_dataset(connection):
    connection.execute("DELETE FROM ratings")

    with pytest.raises(ValueError):
        determine_boundaries(
            connection,
            RATIOS,
        )
