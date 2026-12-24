"""Frozen-policy, batch isolation and final evaluation integrity checks."""

import json
from types import SimpleNamespace

import duckdb
import numpy as np
import pytest

from src.features.history import load_feature_config
from src.models.candidate_features import prepare_snapshots
from src.models.collaborative_retrieval import digest
from src.models.final_catalog_evaluation import (
    POLICY,
    RETRIEVAL,
    SELECTED,
    SHARD_COLUMNS,
    build_and_score_batch,
    evaluate_shards,
    read_shard,
    score_frozen_policy,
    verify_smoke_gate,
    verify_smoke_metrics,
    verify_smoke_scores,
    write_shard,
)

TIMESTAMP = 1500000401


def context():
    return {
        "userId": np.array([1, 1, 1, 2, 2, 2], dtype=np.int32),
        "movieId": np.array([10, 20, 30, 10, 20, 30], dtype=np.int32),
        "timestamp": np.full(6, TIMESTAMP, dtype=np.int64),
        "retrieval_rank": np.array([1, 2, 3, 3, 1, 2], dtype=np.int32),
        "cold_flag": np.array([0, 0, 0, 1, 1, 1], dtype=np.uint8),
    }


def test_locked_weights_and_all_user_routing():
    data = context()
    # The highest ranker score is movie 30 for both users; retrieval remains dominant.
    order, ranks, blend = score_frozen_policy(
        data, np.array([1, 2, 3, 1, 2, 3]), TIMESTAMP
    )
    np.testing.assert_allclose(blend, [0.75, 0.5, 0.25, 0.0, 0.875, 0.625])
    np.testing.assert_array_equal(order, [0, 1, 2, 4, 5, 3])
    np.testing.assert_array_equal(ranks, [1, 2, 3, 1, 2, 3])


def test_blend_can_reorder_close_retrieval_ranks_for_cold_users():
    n = 10
    data = {
        "userId": np.ones(n, dtype=np.int32),
        "movieId": np.arange(1, n + 1, dtype=np.int32),
        "timestamp": np.full(n, TIMESTAMP),
        "retrieval_rank": np.arange(1, n + 1),
        "cold_flag": np.ones(n, dtype=np.uint8),
    }
    raw = np.arange(n, dtype=float)
    raw[1] = 20
    order, _, _ = score_frozen_policy(data, raw, TIMESTAMP)
    assert order[0] == 1


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("retrieval_rank", 2),
        ("movieId", 20),
        ("timestamp", TIMESTAMP + 1),
        ("cold_flag", 1),
        ("userId", 3),
    ],
)
def test_invalid_candidate_context_rejected(column, value):
    data = context()
    data[column][0] = value
    with pytest.raises(ValueError):
        score_frozen_policy(data, np.arange(6), TIMESTAMP)


def test_nonfinite_ranker_score_rejected():
    raw = np.arange(6, dtype=float)
    raw[0] = np.nan
    with pytest.raises(ValueError, match="Invalid vector"):
        score_frozen_policy(context(), raw, TIMESTAMP)


def test_shard_round_trip_and_hash(tmp_path):
    path = tmp_path / "batch.parquet"
    entry = write_shard(path, context(), np.arange(6, dtype=float), TIMESTAMP)
    actual = read_shard(tmp_path, entry)
    assert tuple(actual) == SHARD_COLUMNS
    assert entry["rows"] == 6
    assert entry["users"] == 2
    assert digest(path) == entry["sha256"]
    assert not {"rating", "liked", "relevance"}.intersection(actual)
    with pytest.raises(ValueError, match="checksum"):
        read_shard(tmp_path, {**entry, "sha256": "invalid"})


def test_final_metric_pool_conservation_and_smoke_parity(tmp_path):
    # Both cold users receive their complete unseen catalog.
    data = context()
    data["cold_flag"].fill(1)
    path = tmp_path / "batch.parquet"
    entry = write_shard(path, data, np.arange(6, dtype=float), TIMESTAMP)
    truth = {
        1: (np.array([10, 99]), np.array([1, 1])),
        2: (np.array([20, 30]), np.array([1, 0])),
    }
    catalog = np.array([10, 20, 30])
    metrics, paired = evaluate_shards(
        tmp_path, [entry], catalog, {}, truth, [1, 2], TIMESTAMP, 42
    )
    for result in metrics.values():
        assert result["known_novel_positive_pairs"] == 2
        assert result["all_novel_positive_pairs"] == 3
        assert result["metrics"]["200"]["recall_known_macro"] == 1.0
        assert result["metrics"]["200"]["recall_all_novel_macro"] == 0.75
        assert result["metrics"]["10"]["ndcg_known_macro"] == 1.0
    assert paired["ndcg@10"]["delta"] == 0.0
    verify_smoke_metrics(metrics, metrics)
    parity = verify_smoke_scores(tmp_path, [entry], path, digest(path), TIMESTAMP)
    assert parity["passed"]
    assert parity["rank_mismatches"] == 0
    with pytest.raises(ValueError, match="omitted or duplicated"):
        evaluate_shards(tmp_path, [entry], catalog, {}, truth, [1, 2, 3], TIMESTAMP, 42)


def test_smoke_metric_mismatch_rejected():
    expected = {
        name: {"metrics": {"10": {"ndcg_known_macro": 0.5}}}
        for name in (RETRIEVAL, SELECTED)
    }
    actual = {
        **expected,
        SELECTED: {"metrics": {"10": {"ndcg_known_macro": 0.6}}},
    }
    with pytest.raises(ValueError, match="metric parity"):
        verify_smoke_metrics(actual, expected)


def test_smoke_gate_requires_exact_policy_and_published_manifest(tmp_path):
    report_path = tmp_path / "final_catalog_validation_smoke.json"
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    report = {
        "status": "passed",
        "evaluation_partition": "validation",
        "sample_percentage": 1,
        "test_evaluated": False,
        "models_refit": False,
        "recommendation_selection_sha256": "selection",
        "feature_manifest_sha256": "features",
        "full_budget_recall_preserved": True,
        "selected_policy": SELECTED,
        "batch_count": 4,
        "validation_smoke_parity": {"passed": True},
        "artifact_directory": str(artifact),
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")
    (artifact / "manifest.json").write_bytes(report_path.read_bytes())
    assert verify_smoke_gate(tmp_path, "selection", "features") == digest(report_path)
    with pytest.raises(ValueError, match="contract differs"):
        verify_smoke_gate(tmp_path, "different_selection", "features")
    report["validation_smoke_parity"]["passed"] = False
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="parity"):
        verify_smoke_gate(tmp_path, "selection", "features")


def test_smoke_gate_missing_report(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_smoke_gate(tmp_path, "selection", "features")


class FakeGenerator:
    catalog = SimpleNamespace(movie_ids=np.array([10, 20, 30], dtype=np.int32))

    def recommend(self, user, seen, liked, budget):
        items = np.array(
            [movie for movie in self.catalog.movie_ids if movie not in seen],
            dtype=np.int32,
        )
        return {POLICY: items[:budget]}, bool(len(seen))


class FakeRanker:
    def predict(self, matrix):
        assert matrix.shape[1] == 64
        assert matrix.dtype == np.float32
        assert np.isfinite(matrix).all()
        return matrix[:, 0]


def test_real_feature_build_reuses_snapshots_across_two_batches(tmp_path):
    config = load_feature_config()
    history = {
        1: (np.array([10, 20]), np.array([1, 0])),
        2: (np.array([10, 30]), np.array([1, 1])),
    }
    with duckdb.connect() as connection:
        connection.execute("""
            CREATE TABLE train_split (
                userId INTEGER, movieId INTEGER, rating FLOAT, timestamp BIGINT,
                liked UTINYINT, relevance UTINYINT
            );
            INSERT INTO train_split VALUES
                (1, 10, 4, 1500000100, 1, 2),
                (1, 20, 2, 1500000200, 0, 0),
                (2, 10, 5, 1500000300, 1, 3),
                (2, 30, 4.5, 1500000400, 1, 3);
            CREATE TABLE movies (movieId INTEGER, title VARCHAR, genres VARCHAR);
            INSERT INTO movies VALUES
                (10, 'Example A (1999)', 'Action|Drama'),
                (20, 'Example B (2004)', 'Drama'),
                (30, 'Example C (2010)', 'Action|Comedy');
        """).fetchall()
        prepare_snapshots(connection, config)
        inventory = []
        for index, users in enumerate(([1, 3], [2, 4])):
            entry = build_and_score_batch(
                connection,
                FakeGenerator(),
                users,
                history,
                TIMESTAMP,
                config,
                FakeRanker(),
                1,
                tmp_path / f"batch_{index}.parquet",
            )
            assert entry["rows"] == 4
            assert entry["users"] == 2
            inventory.append(entry)
            assert (
                connection.execute(
                    "SELECT COUNT(*) FROM user_history_snapshot"
                ).fetchall()[0][0]
                == 2
            )
            assert (
                connection.execute("""
                SELECT COUNT(*) FROM information_schema.tables
                WHERE table_name IN (
                    'candidate_requests', 'candidate_keys', 'final_candidate_output',
                    'final_candidate_predictors', 'validation_split'
                )
            """).fetchall()[0][0]
                == 0
            )
        assert sum(entry["rows"] for entry in inventory) == 8
