"""Regression tests for the model dataset contract."""

import json
from pathlib import Path

import duckdb
import pytest

from src.models.dataset import (
    DATASET_SCHEMA,
    FEATURE_COLUMNS,
    FEATURE_GROUPS,
    PARTITIONS,
    TARGET_COLUMNS,
    load_feature_manifest,
    projected_training_sql,
    register_sample,
    register_source,
    training_columns,
    validate_sampling,
)
from src.models.prepare import audit_dataset


@pytest.fixture
def feature_run(tmp_path):
    root = tmp_path / "full"
    counts = {split: 200 for split in PARTITIONS}
    manifest = {
        "status": "passed",
        "sample_percentage": 100,
        "feature_columns": list(FEATURE_COLUMNS),
        "total_columns": len(DATASET_SCHEMA),
        "total_rows": sum(counts.values()),
        "partition_reports": {},
    }
    with duckdb.connect() as connection:
        for index, split in enumerate(PARTITIONS):
            directory = root / split
            directory.mkdir(parents=True)
            file = directory / "part_0000.parquet"
            values = {
                "userId": "i % 100 + 1",
                "movieId": "i + 1",
                "rating": "4.0",
                "timestamp": str(index * 1000) + " + i",
                "liked": "1",
                "relevance": "2",
            }
            projection = ", ".join(
                f'CAST({values.get(name, "0")} AS {dtype}) AS "{name}"'
                for name, dtype in DATASET_SCHEMA
            )
            relation = connection.sql(f"SELECT {projection} FROM range(200) AS t(i)")
            relation.write_parquet(str(file))
            manifest["partition_reports"][split] = {
                "rows": counts[split],
                "files": [file.relative_to(root).as_posix()],
            }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    config = {
        "dataset": {
            "run_directory": str(root),
            "expected_rows": counts,
        },
        "sampling": {"seed": 42, "default_percentage": 10},
        "resources": {"threads": 2, "memory_limit": "1GB"},
    }
    return root, manifest, config


def test_contract():
    assert len(DATASET_SCHEMA) == 70
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS)) == 64
    assert {group: len(cols) for group, cols in FEATURE_GROUPS.items()} == {
        "historical": 21,
        "content": 28,
        "affinity": 15,
    }
    assert not set(FEATURE_COLUMNS) & {
        "userId",
        "movieId",
        "timestamp",
        *TARGET_COLUMNS,
    }


@pytest.mark.parametrize(
    ("task", "target"),
    [
        ("regression", "rating"),
        ("classification", "liked"),
        ("ranking", "relevance"),
    ],
)
def test_model_projection(task, target):
    columns = training_columns(task)
    assert columns == FEATURE_COLUMNS + (target,)
    assert set(columns) & set(TARGET_COLUMNS) == {target}
    assert "userId" not in columns
    assert "movieId" not in columns
    assert "timestamp" not in columns


@pytest.mark.parametrize(("percentage", "seed"), [(0, 42), (101, 42), (1, -1)])
def test_invalid_sample_parameters(percentage, seed):
    with pytest.raises(ValueError):
        validate_sampling(percentage, seed)


def test_full_source_and_projection(feature_run):
    root, manifest, _ = feature_run
    with duckdb.connect() as connection:
        register_source(connection, root, manifest, "train")
        view = register_sample(connection, "train", 100, 42)
        assert connection.execute(f"SELECT COUNT(*) FROM {view}").fetchone()[0] == 200
        result = connection.execute(projected_training_sql(view, "regression"))
        assert tuple(col[0] for col in result.description) == training_columns(
            "regression"
        )


def test_user_preserving_nested_sampling(feature_run):
    root, manifest, _ = feature_run
    with duckdb.connect() as connection:
        for split in ("train", "validation"):
            register_source(connection, root, manifest, split)

        def users(split, percentage):
            view = register_sample(connection, split, percentage, 42)
            return dict(
                connection.execute(
                    f"SELECT userId, COUNT(*) FROM {view} GROUP BY userId"
                ).fetchall()
            )

        small = users("train", 20)
        large = users("train", 80)
        assert small
        assert small == users("train", 20) == users("validation", 20)
        assert set(small) <= set(large)
        assert set(small.values()) == {2}


def test_test_partition_requires_opt_in(feature_run):
    root, manifest, _ = feature_run
    with duckdb.connect() as connection:
        register_source(connection, root, manifest, "test")
        with pytest.raises(ValueError, match="reserved"):
            register_sample(connection, "test", 100, 42)
        view = register_sample(connection, "test", 100, 42, allow_test=True)
        assert connection.execute(f"SELECT COUNT(*) FROM {view}").fetchone()[0] == 200


def test_reject_partial_run(feature_run):
    root, manifest, config = feature_run
    manifest["sample_percentage"] = 10
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="100%"):
        load_feature_manifest(root, config["dataset"]["expected_rows"])


def test_reject_unexpected_parquet(feature_run):
    root, manifest, _ = feature_run
    (root / "train" / "unexpected.parquet").touch()
    with duckdb.connect() as connection, pytest.raises(ValueError, match="inventory"):
        register_source(connection, root, manifest, "train")


def test_reject_schema_drift(feature_run):
    root, manifest, _ = feature_run
    file = root / Path(manifest["partition_reports"]["train"]["files"][0])
    file.unlink()
    with duckdb.connect() as connection:
        connection.sql("SELECT 1 AS userId").write_parquet(str(file))
        with pytest.raises(ValueError, match="schema mismatch"):
            register_source(connection, root, manifest, "train")


def test_audit_reserves_test_labels(feature_run):
    _, _, config = feature_run
    report = audit_dataset(config, 100)
    assert report["status"] == "passed"
    assert report["predictor_count"] == 64
    assert report["partitions"]["train"]["sample_rows"] == 200
    assert report["partitions"]["validation"]["sample_rows"] == 200
    test = report["partitions"]["test"]
    assert test["sample_status"] == "reserved_for_final_evaluation"
    assert "target_distributions" not in test
