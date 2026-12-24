"""Tests for retrieval, cold-start routing, and training-era catalog isolation."""

import hashlib
import json

import duckdb
import numpy as np
import pytest

from src.evaluation.retrieval_metrics import RetrievalAccumulator
from src.models.dataset import CONTRACT_VERSION, DATASET_SCHEMA, FEATURE_COLUMNS
from src.models.retrieval import (
    GENRE_COLUMNS,
    METHODS,
    CandidateGenerator,
    Catalog,
    evaluate_retrieval,
    grouped_history,
    load_catalog,
    top_k,
)


def catalog():
    genres = np.zeros((4, len(GENRE_COLUMNS)), dtype=np.uint8)
    genres[:2, 0] = 1
    genres[2:, 1] = 1
    return Catalog(
        np.array([10, 20, 30, 40]),
        np.array([10, 50, 30, 2]),
        np.array([8, 30, 15, 2]),
        genres,
    )


def test_top_k_deterministic_cutoff_ties():
    movies = np.array([90, 20, 30, 10, 50])
    scores = np.array([0.5, 1.0, 0.5, 0.5, -np.inf])
    np.testing.assert_array_equal(top_k(scores, movies, 2), [20, 10])
    np.testing.assert_array_equal(top_k(scores, movies, 10), [20, 10, 30, 90])


def test_top_k_all_excluded():
    assert top_k(np.full(4, -np.inf), np.arange(4), 2).size == 0


def test_top_k_matches_full_stable_sort():
    rng = np.random.default_rng(42)
    for k in (1, 10, 100, 200):
        movies = rng.permutation(100)
        scores = rng.integers(0, 5, size=100).astype(float)
        scores[::8] = -np.inf
        order = np.lexsort((movies, -scores))
        expected = movies[order[np.isfinite(scores[order])][:k]]
        np.testing.assert_array_equal(top_k(scores, movies, k), expected)


def test_warm_retrieval_excludes_every_seen_movie():
    generator = CandidateGenerator(catalog(), 10.0, 0.5)
    result, profile = generator.recommend(np.array([10, 30]), np.array([10]), 10)
    assert profile
    assert set(result) == set(METHODS)
    for items in result.values():
        assert set(items) == {20, 40}
    assert result["genre_cosine"][0] == 20


def test_cold_and_no_liked_history_use_popularity():
    generator = CandidateGenerator(catalog(), 10.0, 0.5)
    empty = np.array([], dtype=int)
    for seen in (empty, np.array([20])):
        result, profile = generator.recommend(seen, empty, 2)
        assert not profile
        np.testing.assert_array_equal(result["genre_cosine"], result["popularity"])
        np.testing.assert_array_equal(
            result["genre_quality_hybrid"], result["popularity"]
        )
        assert not set(result["popularity"]) & set(seen)


def test_missing_genre_profile_uses_popularity():
    source = catalog()
    genres = source.genres.copy()
    genres[0] = 0
    generator = CandidateGenerator(
        Catalog(source.movie_ids, source.counts, source.positive_counts, genres),
        10.0,
        0.5,
    )
    result, profile = generator.recommend(np.array([10]), np.array([10]), 2)
    assert not profile
    np.testing.assert_array_equal(result["genre_cosine"], result["popularity"])


def test_history_must_be_in_catalog_and_liked_subset():
    generator = CandidateGenerator(catalog(), 10.0, 0.5)
    with pytest.raises(ValueError, match="outside the catalog"):
        generator.recommend(np.array([999]), np.array([999]), 2)
    with pytest.raises(ValueError, match="seen history"):
        generator.recommend(np.array([10]), np.array([20]), 2)


def test_known_and_all_novel_recall_denominators():
    accumulator = RetrievalAccumulator((1, 2), np.array([10, 20, 30, 40]))
    accumulator.update([20, 30], {20, 40}, {20, 40, 99}, seen={10}, cold=False)
    accumulator.update([30, 10], {30}, {30}, seen=set(), cold=True)
    accumulator.update([10, 20], set(), {100}, seen=set(), cold=True)
    report = accumulator.report()
    assert report["known_positive_eligible_users"] == {"all": 2, "warm": 1, "cold": 1}
    assert report["all_novel_positive_eligible_users"] == 3
    assert report["catalog_reachable_positive_fraction"] == pytest.approx(3 / 5)
    metrics = report["metrics"]["1"]
    assert metrics["recall_known_macro"] == pytest.approx(0.75)
    assert metrics["recall_known_micro"] == pytest.approx(2 / 3)
    assert metrics["recall_all_novel_macro"] == pytest.approx((1 / 3 + 1) / 3)
    assert metrics["warm_recall_known"] == 0.5
    assert metrics["cold_recall_known"] == 1.0
    assert metrics["catalog_coverage"] == 0.75


def test_retrieval_rejects_leakage_duplicates_and_unknown_candidates():
    accumulator = RetrievalAccumulator((2,), np.array([10, 20, 30]))
    for items in ([10, 20], [20, 20], [20, 99]):
        with pytest.raises(ValueError):
            accumulator.update(items, {20}, {20}, seen={10}, cold=False)


def test_grouped_history_requires_unique_ordered_pairs():
    values = {
        "userId": np.array([1, 1]),
        "movieId": np.array([2, 2]),
        "liked": np.array([1, 0]),
    }
    with pytest.raises(ValueError, match="ordered unique"):
        grouped_history(values)


def test_catalog_genre_consistency():
    with duckdb.connect() as connection:
        genres = ", ".join(f"0 AS {name}" for name in GENRE_COLUMNS)
        connection.execute(
            f"CREATE TABLE source AS SELECT 1 AS movieId, 1 AS liked, {genres}"
        )
        connection.execute("INSERT INTO source SELECT * FROM source")
        result = load_catalog(connection, "source")
        assert result.counts[0] == 2
        assert result.positive_counts[0] == 2
        connection.execute(f"UPDATE source SET {GENRE_COLUMNS[0]} = 1 WHERE rowid = 0")
        with pytest.raises(ValueError, match="vary"):
            load_catalog(connection, "source")


def test_end_to_end_validation_catalog_without_test_files(tmp_path):
    root = tmp_path / "full"
    reports = tmp_path / "reports"
    reports.mkdir()
    # The training catalog includes 10,20,30,40; movie 50 is first seen in validation.
    inputs = {
        "train": "(1,10,1,1),(1,20,0,2),(3,30,1,3),(3,40,1,4),(1,10,1,5)",
        "validation": "(1,10,1,10),(1,30,1,11),(1,50,1,12),(2,20,0,13),(2,20,1,14),(2,40,0,15)",
    }
    counts = {"train": 5, "validation": 6, "test": 1}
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
    settings = {
        "cutoffs": [1, 2],
        "selection_cutoff": 2,
        "smoothing": 10.0,
        "content_weight": 0.5,
    }
    report = evaluate_retrieval(config, settings, 100)
    assert report["status"] == "passed"
    assert report["test_evaluated"] is False
    assert report["training_catalog_movies"] == 4
    assert report["validation_unique_pairs"] == 5
    assert report["excluded_train_seen_positive_pairs"] == 1
    assert report["profile_query_users"] == 1
    for result in report["methods"].values():
        assert result["known_novel_positive_pairs"] == 2
        assert result["all_novel_positive_pairs"] == 3
        assert result["cold_query_users"] == 1
