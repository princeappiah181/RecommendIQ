"""Regression tests for rank fusion, fixed budgets and fallback routing."""

import json

import duckdb
import numpy as np
import pytest

from src.models.collaborative_retrieval import CollaborativeGenerator, LatentFactors
from src.models.hybrid_retrieval import (
    HybridGenerator,
    compare_vectors,
    interleave_unique,
    reciprocal_rank_fusion,
    run,
    validate_hybrid_config,
)
from src.models.retrieval import (
    GENRE_COLUMNS,
    CandidateGenerator,
    Catalog,
    evaluate_retrieval,
)


def settings():
    return {
        "version": "1.0.0",
        "source_depth": 5,
        "rrf_constant": 60,
        "bootstrap_repetitions": 100,
        "policies": {
            "rrf": {"method": "rrf", "weights": {"svd_dot": 0.75, "popularity": 0.25}},
            "interleave": {
                "method": "interleave",
                "schedule": ["svd_dot", "popularity", "svd_cosine"],
            },
        },
    }


def test_rrf_matches_manual_calculation():
    sources = {"a": np.array([1, 2, 3]), "b": np.array([3, 2, 4])}
    result = reciprocal_rank_fusion(sources, {"a": 0.5, "b": 0.5}, 4, 60)
    np.testing.assert_array_equal(result, [3, 2, 1, 4])


def test_rrf_resolves_equal_scores_by_movie_id():
    sources = {"a": np.array([20]), "b": np.array([10])}
    np.testing.assert_array_equal(
        reciprocal_rank_fusion(sources, {"a": 0.5, "b": 0.5}, 2, 60), [10, 20]
    )


def test_interleave_deduplicates_and_refills_exhausted_sources():
    sources = {"a": np.array([1, 2, 3]), "b": np.array([1, 4, 5])}
    result = interleave_unique(sources, ["a", "a", "b"], 10)
    np.testing.assert_array_equal(result, [1, 2, 4, 3, 5])
    np.testing.assert_array_equal(
        interleave_unique(sources, ["a", "a", "b"], 3), result[:3]
    )


def test_duplicate_source_ids_rejected():
    sources = {"a": np.array([1, 1])}
    with pytest.raises(ValueError, match="unique"):
        reciprocal_rank_fusion(sources, {"a": 1.0}, 10, 60)
    with pytest.raises(ValueError, match="unique"):
        interleave_unique(sources, ["a"], 10)


@pytest.mark.parametrize(
    "key,value",
    [("source_depth", 0), ("rrf_constant", -1), ("bootstrap_repetitions", 1)],
)
def test_invalid_hybrid_config(key, value):
    cfg = settings()
    cfg[key] = value
    with pytest.raises(ValueError):
        validate_hybrid_config(cfg)


def test_hybrid_config_rejects_invalid_weights():
    cfg = settings()
    cfg["policies"]["rrf"]["weights"]["svd_dot"] = 0.5
    with pytest.raises(ValueError, match="weights"):
        validate_hybrid_config(cfg)


def test_hybrid_fixed_budget_cold_fallback_and_prefix_stability():
    catalog = Catalog(
        np.array([10, 20, 30, 40, 50]),
        np.array([1, 2, 3, 4, 5]),
        np.array([1, 1, 1, 1, 0]),
        np.ones((5, len(GENRE_COLUMNS)), dtype=np.uint8),
    )
    factors = LatentFactors(
        np.array([1]),
        catalog.movie_ids,
        np.array([[1.0, 0.0]], dtype=np.float32),
        np.array([[1, 0], [0.9, 0.1], [0.2, 1], [0, 1], [0, 0]], dtype=np.float32),
        np.array([1, 1, 1, 1, 0]),
        np.array([2, 1], dtype=np.float32),
    )
    generator = HybridGenerator(
        CollaborativeGenerator(catalog, factors),
        CandidateGenerator(catalog, 10, 0.5),
        settings(),
    )
    seen = np.array([10])
    small, personalized = generator.recommend(1, seen, seen, 2)
    big, _ = generator.recommend(1, seen, seen, 4)
    assert personalized
    for name, result in big.items():
        assert set(result) == {20, 30, 40, 50}
        np.testing.assert_array_equal(small[name], result[:2])
    empty = np.array([], dtype=int)
    cold, personalized = generator.recommend(99, empty, empty, 3)
    assert not personalized
    for name in settings()["policies"]:
        np.testing.assert_array_equal(cold[name], cold["popularity"])
    with pytest.raises(ValueError, match="depth"):
        generator.recommend(1, seen, seen, 6)


def test_paired_comparison_correctly_labels_reference():
    result = compare_vectors([0.1, 0.2], [0.3, 0.4], 100, 42)
    assert result["direction"] == "candidate_minus_svd_dot"
    assert result["delta"] == pytest.approx(0.2)


def test_end_to_end_reproduces_sources_and_never_reads_test(tmp_path):
    import hashlib

    from src.models.collaborative_retrieval import run as run_collaborative
    from src.models.dataset import CONTRACT_VERSION, DATASET_SCHEMA, FEATURE_COLUMNS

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
    collaborative = {
        "n_components": 2,
        "n_iter": 3,
        "bootstrap_repetitions": 100,
        "artifacts": {
            "directory": str(tmp_path / "artifacts"),
            "run_name": "synthetic",
        },
    }
    baseline = evaluate_retrieval(config, retrieval, 100)
    (reports / "retrieval_baselines_100pct.json").write_text(
        json.dumps(baseline), encoding="utf-8"
    )
    previous = run_collaborative(config, retrieval, collaborative, 100)
    (reports / "collaborative_retrieval_100pct.json").write_text(
        json.dumps(previous), encoding="utf-8"
    )
    result = run(config, retrieval, collaborative, settings(), 100)
    assert result["status"] == "passed" and result["test_evaluated"] is False
    assert result["methods"]["svd_dot"] == previous["methods"]["svd_dot"]
    assert (
        result["methods"]["genre_quality_hybrid"]
        == baseline["methods"]["genre_quality_hybrid"]
    )
    for name in settings()["policies"]:
        assert (
            result["methods"][name]["metrics"]["2"]["cold_recall_known"]
            == previous["methods"]["popularity"]["metrics"]["2"]["cold_recall_known"]
        )
