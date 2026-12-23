"""Integration tests for affinity orchestration and benchmark equivalence."""

import json

import duckdb
import pytest

from scripts.benchmark_affinity import (
    compare_affinity_features,
    export_parquet,
    register_parquet,
)
from scripts.summarize_affinity_benchmarks import summarize
from src.features.affinity import (
    AFFINITY_FEATURES,
    build_affinity_features,
    build_training_genre_history,
)
from src.features.optimized_affinity import materialize_training_affinity


@pytest.fixture
def affinity_config():
    return {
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
    }


def optimization_config(buckets):
    return {
        "batching": {"affinity_user_buckets": buckets},
        "storage": {"compression": "zstd"},
        "resources": {"minimum_free_disk_gib": 0.01},
    }


@pytest.fixture
def connection():
    """Include simultaneous ratings, multi-genre and missing-genre movies."""
    con = duckdb.connect()
    con.execute("SET threads=2")
    con.execute("""
        CREATE TABLE train_split (
            userId INTEGER, movieId INTEGER, rating DOUBLE, timestamp BIGINT
        )
    """)
    con.executemany(
        "INSERT INTO train_split VALUES (?, ?, ?, ?)",
        [
            (1, 10, 5.0, 100),
            (1, 20, 3.0, 200),
            (1, 30, 4.0, 200),
            (1, 40, 4.5, 300),
            (1, 60, 3.5, 500),
            (2, 10, 2.0, 100),
            (2, 20, 4.0, 200),
            (2, 40, 5.0, 300),
            (3, 30, 4.0, 100),
            (3, 60, 5.0, 200),
        ],
    )
    con.execute("""
        CREATE TABLE movie_genre_bridge (movieId INTEGER, genre_id UTINYINT)
    """)
    con.executemany(
        "INSERT INTO movie_genre_bridge VALUES (?, ?)",
        [(10, 0), (10, 1), (20, 0), (30, 0), (30, 2), (40, 1)],
    )
    con.execute("""
        CREATE TABLE train_content_features AS
        SELECT *, CAST(rating >= 4 AS UTINYINT) AS liked,
            CASE WHEN rating >= 4.5 THEN 3 WHEN rating >= 4 THEN 2
                 WHEN rating >= 3 THEN 1 ELSE 0 END AS relevance,
            COALESCE(AVG(rating) OVER w, 2.75) AS user_mean_rating,
            COALESCE(AVG(CAST(rating >= 4 AS DOUBLE)) OVER w, 0.5)
                AS user_positive_ratio
        FROM train_split
        WINDOW w AS (PARTITION BY userId ORDER BY timestamp
            RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
    """)
    try:
        yield con
    finally:
        con.close()


@pytest.fixture
def outputs(connection, affinity_config):
    """Independent mutable SQL tables for comparison failure tests."""
    build_training_genre_history(connection, affinity_config)
    build_affinity_features(connection, "train", affinity_config)
    connection.execute("""
        CREATE TABLE reference_affinity AS SELECT * FROM train_affinity_features
    """)
    connection.execute("""
        CREATE TABLE optimized_affinity AS SELECT * FROM reference_affinity
    """)
    return connection


@pytest.mark.parametrize("buckets", [1, 4, 8])
def test_materialized_affinity_equivalence(
    connection, affinity_config, tmp_path, buckets
):
    con = connection
    build_training_genre_history(con, affinity_config)
    build_affinity_features(con, "train", affinity_config)
    reference = tmp_path / "reference.parquet"
    export_parquet(con, "train_affinity_features", reference, "zstd")
    inventory = materialize_training_affinity(
        con, affinity_config, optimization_config(buckets), tmp_path / "batches"
    )
    assert inventory["row_count"] == 10
    assert inventory["user_buckets"] == buckets
    assert len(inventory["files"]) == buckets
    assert sum(record["row_count"] for record in inventory["files"]) == 10
    files = [record["file"] for record in inventory["files"]]
    assert len(set(files)) == buckets
    assert all(
        (tmp_path / "batches" / f"bucket_{i:04d}.parquet").exists()
        for i in range(buckets)
    )
    assert not list((tmp_path / "batches").glob("*.tmp.parquet"))
    register_parquet(con, "reference_affinity", [reference])
    register_parquet(con, "optimized_affinity", files)
    result = compare_affinity_features(con, buckets)
    assert result["passed"]
    assert result["compared_rows"] == 10
    assert len(result["features"]) == len(AFFINITY_FEATURES)
    assert sum(result["original_value_mismatches"].values()) == 0
    assert result["feature_mismatches"] == 0
    if buckets == 8:
        assert any(record["row_count"] == 0 for record in inventory["files"])


def test_stale_directory_rejected(connection, affinity_config, tmp_path):
    (tmp_path / "stale.parquet").touch()
    with pytest.raises(ValueError, match="empty"):
        materialize_training_affinity(
            connection, affinity_config, optimization_config(4), tmp_path
        )


def test_duplicate_detected(outputs):
    outputs.execute("""
        INSERT INTO optimized_affinity
        SELECT * FROM optimized_affinity WHERE userId=1 AND movieId=10
    """)
    # Match total count to avoid passing merely because of a total-count check.
    outputs.execute("DELETE FROM optimized_affinity WHERE userId=3 AND movieId=60")
    with pytest.raises(RuntimeError, match="duplicate"):
        compare_affinity_features(outputs, 1)


def test_missing_key_detected(outputs):
    outputs.execute("UPDATE optimized_affinity SET movieId=999 WHERE movieId=60")
    with pytest.raises(RuntimeError, match="missing interaction keys"):
        compare_affinity_features(outputs, 1)


def test_count_mismatch_detected(outputs):
    outputs.execute("DELETE FROM optimized_affinity WHERE movieId=60")
    with pytest.raises(RuntimeError, match="row count"):
        compare_affinity_features(outputs, 4)


def test_original_value_mutation_detected(outputs):
    outputs.execute("UPDATE optimized_affinity SET liked=1-liked WHERE userId=1")
    result = compare_affinity_features(outputs, 4)
    assert not result["passed"]
    assert result["original_value_mismatches"] == {"reference": 0, "optimized": 5}


def test_shared_original_mutation_detected(outputs):
    # Equal reference/optimized outputs are insufficient if both alter input.
    for relation in ("reference_affinity", "optimized_affinity"):
        outputs.execute(f"UPDATE {relation} SET rating=0.5 WHERE userId=1")
    result = compare_affinity_features(outputs, 4)
    assert not result["passed"]
    assert result["original_value_mismatches"] == {"reference": 5, "optimized": 5}


@pytest.mark.parametrize("value", ["NULL", "'NaN'::DOUBLE", "'Infinity'::DOUBLE"])
def test_nonfinite_detected(outputs, value):
    outputs.execute(f"""
        UPDATE optimized_affinity SET affinity_rating_mean={value}
        WHERE userId=1 AND movieId=10
    """)
    result = compare_affinity_features(outputs, 4)
    assert not result["passed"]
    assert result["feature_mismatches"] == 1


@pytest.mark.parametrize(("difference", "passed"), [(1e-10, True), (1e-3, False)])
def test_floating_tolerance(outputs, difference, passed):
    outputs.execute(
        """
        UPDATE optimized_affinity
        SET affinity_rating_mean=affinity_rating_mean + ?
        WHERE userId=1 AND movieId=10
    """,
        [difference],
    )
    result = compare_affinity_features(outputs, 4)
    assert result["passed"] is passed
    assert result["feature_mismatches"] == (0 if passed else 1)


def test_counts_compared_exactly(outputs):
    outputs.execute("""
        UPDATE optimized_affinity SET affinity_genre_count=affinity_genre_count+1
        WHERE userId=1 AND movieId=10
    """)
    result = compare_affinity_features(outputs, 4, relative_tolerance=1.0)
    assert not result["passed"]
    assert result["feature_mismatches"] == 1


def test_schema_mismatch_detected(outputs):
    outputs.execute("ALTER TABLE optimized_affinity DROP COLUMN affinity_rating_mean")
    with pytest.raises(RuntimeError, match="schemas differ"):
        compare_affinity_features(outputs, 4)


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_invalid_tolerance(outputs, value):
    with pytest.raises(ValueError, match="Tolerances"):
        compare_affinity_features(outputs, 4, relative_tolerance=value)


def test_summary_preserves_failed_runs(tmp_path):
    success = {
        "sample_percentage": 1,
        "user_buckets": 4,
        "status": "success",
        "equivalence": {
            "passed": True,
            "feature_mismatches": 0,
            "maximum_absolute_difference": 0.0,
            "original_value_mismatches": {"reference": 0, "optimized": 0},
        },
    }
    failed = {
        "sample_percentage": 5,
        "user_buckets": 16,
        "status": "failed",
        "error": "Example resource failure",
    }
    (tmp_path / "affinity_1pct_u4.json").write_text(
        json.dumps(success), encoding="utf-8"
    )
    (tmp_path / "affinity_5pct_u16.json").write_text(
        json.dumps(failed), encoding="utf-8"
    )
    output, records = summarize(tmp_path)
    assert output.exists()
    assert records[0]["equivalence_passed"] is True
    assert records[1]["equivalence_passed"] is None
    assert records[1]["status"] == "failed"
    assert records[1]["error"] == "Example resource failure"


@pytest.mark.parametrize("buckets", [1, 8])
@pytest.mark.parametrize("partition_content", [False, True])
@pytest.mark.parametrize("single_validation", [False, True])
def test_production_affinity_equivalence(
    connection,
    affinity_config,
    tmp_path,
    monkeypatch,
    buckets,
    partition_content,
    single_validation,
):
    """All production execution strategies must preserve equivalence."""

    from src.features import optimized_affinity as optimized

    build_training_genre_history(connection, affinity_config)
    build_affinity_features(connection, "train", affinity_config)

    reference = tmp_path / "reference.parquet"

    export_parquet(
        connection,
        "train_affinity_features",
        reference,
        "zstd",
    )

    calls = 0
    original_validate = optimized.validate_affinity_batch

    def counted_validation(con):
        nonlocal calls
        calls += 1
        return original_validate(con)

    monkeypatch.setattr(
        optimized,
        "validate_affinity_batch",
        counted_validation,
    )

    inventory = optimized.materialize_training_affinity(
        connection,
        affinity_config,
        optimization_config(buckets),
        tmp_path / "batches",
        partition_content=partition_content,
        single_validation=single_validation,
    )

    assert inventory["row_count"] == 10
    assert len(inventory["files"]) == buckets
    assert inventory["partition_content"] == partition_content
    assert inventory["single_validation"] == single_validation

    expected_validations = buckets if single_validation else buckets * 2

    assert calls == expected_validations

    if partition_content:
        assert inventory["content_partition_files"] > 0
    else:
        assert inventory["content_partition_files"] == 0

    assert not list(tmp_path.glob("affinity_content_*"))

    register_parquet(
        connection,
        "reference_affinity",
        [reference],
    )

    register_parquet(
        connection,
        "optimized_affinity",
        [record["file"] for record in inventory["files"]],
    )

    result = compare_affinity_features(connection, 4)

    assert result["passed"]
    assert result["compared_rows"] == 10
    assert result["feature_mismatches"] == 0

    assert result["original_value_mismatches"] == {
        "reference": 0,
        "optimized": 0,
    }


@pytest.mark.parametrize("partition_content", [False, True])
def test_single_validation_rejects_corrupted_batch(
    connection,
    affinity_config,
    tmp_path,
    monkeypatch,
    partition_content,
):
    """Deferred validation must still prevent invalid exports."""

    from src.features import optimized_affinity as optimized

    original_build = optimized._build_training_affinity_batch

    def corrupt_batch(*args, **kwargs):
        original_build(*args, **kwargs)

        connection.execute("""
            UPDATE train_affinity_batch
            SET affinity_rating_mean = NULL
        """)

    monkeypatch.setattr(
        optimized,
        "_build_training_affinity_batch",
        corrupt_batch,
    )

    output = tmp_path / "batches"

    with pytest.raises(
        RuntimeError,
        match="Null or non-finite",
    ):
        optimized.materialize_training_affinity(
            connection,
            affinity_config,
            optimization_config(1),
            output,
            partition_content=partition_content,
            single_validation=True,
        )

    assert not list(output.glob("*.parquet"))
    assert not list(tmp_path.glob("affinity_content_*"))
