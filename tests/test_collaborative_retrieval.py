"""Tests for sparse training, artifact provenance and collaborative retrieval."""

import duckdb
import numpy as np
import pytest

from src.models.collaborative_retrieval import (
    CollaborativeGenerator,
    LatentFactors,
    build_positive_matrix,
    fit_factors,
    fit_or_load,
    paired_recall,
    positive_pairs,
    verify_baseline,
)
from src.models.retrieval import GENRE_COLUMNS, Catalog


def catalog():
    return Catalog(
        np.array([10, 20, 30, 40, 50]),
        np.array([10, 20, 30, 40, 50]),
        np.array([5, 10, 15, 20, 0]),
        np.zeros((5, len(GENRE_COLUMNS)), dtype=np.uint8),
    )


def interactions():
    return np.array([1, 1, 2, 2, 3, 3, 4, 4]), np.array(
        [10, 20, 10, 20, 30, 40, 30, 40]
    )


def test_sparse_matrix_preserves_positive_pairs_and_unsupported_movies():
    users, movies = interactions()
    unique, matrix, support = build_positive_matrix(catalog(), users, movies)
    np.testing.assert_array_equal(unique, [1, 2, 3, 4])
    assert matrix.shape == (4, 5)
    assert matrix.nnz == 8
    assert matrix.dtype == np.float32
    np.testing.assert_array_equal(support, [2, 2, 2, 2, 0])
    np.testing.assert_array_equal(
        matrix.toarray(),
        [[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 1, 1, 0]],
    )


@pytest.mark.parametrize(
    "users,movies",
    [([1, 1], [10, 10]), ([2, 1], [10, 20]), ([1, 1], [20, 10]), ([1], [999])],
)
def test_invalid_positive_pairs_rejected(users, movies):
    with pytest.raises(ValueError):
        build_positive_matrix(catalog(), np.array(users), np.array(movies))


def test_latest_training_rating_controls_positive_membership():
    with duckdb.connect() as connection:
        connection.execute("""
            CREATE TABLE history AS SELECT * FROM (VALUES
                (1,10,1,1),(1,10,0,2),(1,20,0,3),(1,20,1,4),(2,30,1,5)
            ) t(userId,movieId,liked,timestamp)
        """)
        rows = positive_pairs(connection, "history")
    np.testing.assert_array_equal(rows["userId"], [1, 2])
    np.testing.assert_array_equal(rows["movieId"], [20, 30])


def test_real_svd_fitting_and_non_pickle_roundtrip(tmp_path):
    source = catalog()
    users, movies = interactions()
    unique, matrix, support = build_positive_matrix(source, users, movies)
    factors, report = fit_factors(source, unique, matrix, support, 2, 3, 42, 1)
    assert factors.user_vectors.shape == (4, 2)
    assert factors.movie_vectors.shape == (5, 2)
    assert report["positive_pairs"] == 8
    assert report["movies_with_positive_support"] == 4
    path = tmp_path / "factors.npz"
    np.savez(path, **factors.arrays())
    loaded = LatentFactors.read(path)
    for key, array in factors.arrays().items():
        np.testing.assert_array_equal(loaded.arrays()[key], array)


def test_warm_svd_excludes_seen_and_fills_from_catalog():
    source = catalog()
    factors = LatentFactors(
        np.array([1]),
        source.movie_ids,
        np.array([[1.0, 0.0]], dtype=np.float32),
        np.array([[1, 0], [0.9, 0.1], [0.1, 1], [0, 1], [0, 0]], dtype=np.float32),
        np.array([1, 1, 1, 1, 0]),
        np.array([2, 1], dtype=np.float32),
    )
    generator = CollaborativeGenerator(source, factors)
    recommendations, personalized = generator.recommend(1, np.array([10]), 4)
    assert personalized
    for method in ("svd_dot", "svd_cosine"):
        assert recommendations[method][0] == 20
        assert recommendations[method][-1] == 50
        assert set(recommendations[method]) == {20, 30, 40, 50}


def test_cold_and_warm_without_positive_factors_fall_back_exactly():
    source = catalog()
    users, movies = interactions()
    unique, matrix, support = build_positive_matrix(source, users, movies)
    factors, _ = fit_factors(source, unique, matrix, support, 2, 3, 42, 1)
    generator = CollaborativeGenerator(source, factors)
    for history in (np.array([], dtype=int), np.array([50])):
        result, personalized = generator.recommend(99, history, 3)
        assert not personalized
        np.testing.assert_array_equal(result["popularity"], result["svd_dot"])
        np.testing.assert_array_equal(result["popularity"], result["svd_cosine"])
        assert not set(history) & set(result["svd_dot"])


def test_paired_recall_bootstrap_deterministic():
    first = [0.0, 0.2, 0.4, 0.5]
    second = [0.1, 0.3, 0.5, 0.6]
    result = paired_recall(first, second, 200, 42)
    assert result == paired_recall(first, second, 200, 42)
    assert result["delta"] == pytest.approx(0.1)
    assert result["ci95_lower"] == pytest.approx(0.1)
    assert result["ci95_upper"] == pytest.approx(0.1)
    assert paired_recall([], [], 200, 42)["delta"] is None


def test_baseline_contract_rejects_changed_provenance():
    baseline = {
        "status": "passed",
        "test_evaluated": False,
        "evaluation_partition": "validation",
        "seed": 42,
    }
    verify_baseline(baseline, {"seed": 42})
    with pytest.raises(ValueError, match="differs"):
        verify_baseline(baseline, {"seed": 43})


def test_artifact_reuse_checks_provenance_and_checksum(tmp_path):
    source = catalog()
    settings = {
        "n_components": 2,
        "n_iter": 3,
        "artifacts": {"directory": str(tmp_path), "run_name": "test_svd"},
    }
    metadata = {"seed": 42, "feature_manifest_sha256": "synthetic"}
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE train AS SELECT * FROM (VALUES
                (1,10,1,1),(1,20,1,2),(2,10,1,3),(2,20,1,4),
                (3,30,1,5),(3,40,1,6),(4,30,1,7),(4,40,1,8)
            ) t(userId,movieId,liked,timestamp)
        """)
        factors, report, output, reused = fit_or_load(
            con, "train", source, settings, metadata, 1
        )
        assert not reused
        second, second_report, _, reused = fit_or_load(
            con, "train", source, settings, metadata, 1
        )
        assert reused and report == second_report
        np.testing.assert_array_equal(factors.user_vectors, second.user_vectors)
        with pytest.raises(ValueError, match="training contract"):
            fit_or_load(con, "train", source, settings, dict(metadata, seed=43), 1)
        with (output / "factors.npz").open("ab") as file:
            file.write(b"corrupt")
        with pytest.raises(ValueError, match="checksum"):
            fit_or_load(con, "train", source, settings, metadata, 1)


def test_benchmark_reproduces_retrieval_baseline_without_test_files(tmp_path):
    import hashlib
    import json

    from src.models.collaborative_retrieval import run
    from src.models.dataset import CONTRACT_VERSION, DATASET_SCHEMA, FEATURE_COLUMNS
    from src.models.retrieval import evaluate_retrieval

    root = tmp_path / "full"
    reports = tmp_path / "reports"
    reports.mkdir()
    inputs = {
        "train": "(1,10,1,1),(1,20,1,2),(3,30,1,3),(3,40,1,4),(4,20,1,5),(4,30,1,6)",
        "validation": "(1,10,1,10),(1,30,1,11),(1,50,1,12),(2,20,0,13),(2,20,1,14),(2,40,0,15)",
    }
    counts = {"train": 6, "validation": 6, "test": 1}
    manifest = {
        "status": "passed",
        "sample_percentage": 100,
        "feature_columns": list(FEATURE_COLUMNS),
        "total_columns": len(DATASET_SCHEMA),
        "total_rows": sum(counts.values()),
        "partition_reports": {"test": {"rows": 1, "files": ["test/missing.parquet"]}},
    }
    with duckdb.connect() as connection:
        for split, data in inputs.items():
            directory = root / split
            directory.mkdir(parents=True)
            file = directory / "part.parquet"
            values = {
                "userId": "u",
                "movieId": "m",
                "timestamp": "ts",
                "liked": "l",
                "rating": "CASE WHEN l=1 THEN 4.0 ELSE 3.0 END",
                "relevance": "CASE WHEN l=1 THEN 2 ELSE 1 END",
                GENRE_COLUMNS[0]: "1",
            }
            projection = ", ".join(
                f'CAST({values.get(name, "0")} AS {dtype}) AS "{name}"'
                for name, dtype in DATASET_SCHEMA
            )
            connection.sql(
                f"SELECT {projection} FROM (VALUES {data}) t(u,m,l,ts)"
            ).write_parquet(str(file))
            manifest["partition_reports"][split] = {
                "rows": counts[split],
                "files": [file.relative_to(root).as_posix()],
            }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    audit = {
        "status": "passed",
        "sample_percentage": 100,
        "seed": 42,
        "contract_version": CONTRACT_VERSION,
        "duckdb_version": duckdb.__version__,
        "feature_manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "partitions": {
            "validation": {
                "sample_rows": 6,
                "sample_users": 2,
                "invalid_feature_rows": 0,
                "invalid_target_or_metadata_rows": 0,
            }
        },
    }
    (reports / "dataset_audit_100pct.json").write_text(
        json.dumps(audit), encoding="utf-8"
    )
    config = {
        "dataset": {"run_directory": str(root), "expected_rows": counts},
        "sampling": {"seed": 42},
        "resources": {"threads": 1, "memory_limit": "1GB"},
        "reports": {"directory": str(reports)},
    }
    retrieval = {
        "cutoffs": [1, 2],
        "selection_cutoff": 2,
        "smoothing": 10.0,
        "content_weight": 0.5,
    }
    baseline = evaluate_retrieval(config, retrieval, 100)
    (reports / "retrieval_baselines_100pct.json").write_text(
        json.dumps(baseline), encoding="utf-8"
    )
    settings = {
        "n_components": 2,
        "n_iter": 3,
        "bootstrap_repetitions": 100,
        "artifacts": {
            "directory": str(tmp_path / "artifacts"),
            "run_name": "synthetic",
        },
    }
    report = run(config, retrieval, settings, 100)
    assert report["status"] == "passed" and report["test_evaluated"] is False
    assert report["personalized_query_users"] == 1
    assert report["popularity_fallback_users"] == 1
    assert report["methods"]["popularity"] == baseline["methods"]["popularity"]
    for method in ("svd_dot", "svd_cosine"):
        assert (
            report["methods"][method]["metrics"]["2"]["cold_recall_known"]
            == report["methods"]["popularity"]["metrics"]["2"]["cold_recall_known"]
        )
