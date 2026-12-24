"""Tests for deterministic user grouping and observed-candidate ranker training."""

import duckdb
import numpy as np
import pytest

from src.evaluation.ranking_metrics import prepare_ranking_cohort, ranking_metrics
from src.models import train_ranking as trainer
from src.models.ranking_baselines import RANKING_MODELS


def test_informative_group_sizes_and_row_order():
    users = np.array([1, 1, 1, 2, 2, 3, 4, 4])
    movies = np.array([10, 20, 30, 5, 6, 1, 2, 3])
    grades = np.array([0, 2, 3, 2, 2, 1, 1, 3])
    keep, groups = trainer.informative_query_groups(users, movies, grades)
    np.testing.assert_array_equal(
        keep, [True, True, True, False, False, False, True, True]
    )
    np.testing.assert_array_equal(groups, [3, 2])
    assert groups.sum() == keep.sum()


@pytest.mark.parametrize(
    ("users", "movies", "labels"),
    [
        ([2, 1], [1, 2], [0, 3]),
        ([1, 1], [2, 2], [0, 3]),
        ([1, 1], [2, 1], [0, 3]),
        ([1, 1], [1, 2], [0, 4]),
        ([1, 1], [1, 2], [2, 2]),
        ([1, 2], [1, 2], [0, 3]),
    ],
)
def test_invalid_or_noninformative_groups_rejected(users, movies, labels):
    with pytest.raises(ValueError):
        trainer.informative_query_groups(
            np.asarray(users), np.asarray(movies), np.asarray(labels)
        )


def test_deduplication_retains_latest_observation():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE source(userId INTEGER, movieId INTEGER, timestamp BIGINT,
                relevance UTINYINT)
        """)
        con.execute(
            "INSERT INTO source VALUES (1, 2, 10, 0), (1, 2, 20, 3), (2, 2, 5, 1)"
        )
        trainer.register_candidates(con, "source", "candidates")
        rows = con.execute(
            "SELECT * FROM candidates ORDER BY userId, movieId"
        ).fetchall()
    assert rows == [(1, 2, 20, 3), (2, 2, 5, 1)]


def test_duplicate_timestamp_is_rejected():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE source AS SELECT * FROM
                (VALUES (1, 2, 10, 0), (1, 2, 10, 3))
                AS t(userId, movieId, timestamp, relevance)
        """)
        with pytest.raises(ValueError, match="Duplicate candidate"):
            trainer.register_candidates(con, "source", "candidates")


def test_metric_cohort_and_grouped_fit():
    users = np.array([1, 1, 1, 2, 2, 2])
    movies = np.array([1, 2, 3, 1, 2, 3])
    grades = np.array([0, 2, 3, 1, 3, 0])
    features = grades.reshape(-1, 1).astype(np.float32)
    cohort = prepare_ranking_cohort(users, movies, grades, grades >= 2, (2,))

    class FakeRanker:
        def fit(self, x, y, group):
            np.testing.assert_array_equal(y, grades)
            np.testing.assert_array_equal(group, [3, 3])
            assert x.shape == (6, 1)

        def predict(self, x):
            return x[:, 0]

    report = trainer.fit_ranker(
        FakeRanker(), (features, grades, np.array([3, 3])), features, cohort, 1
    )
    assert report["metrics"]["2"]["ndcg"] == pytest.approx(1.0)
    assert report["metrics"]["2"]["recall"] == pytest.approx(1.0)


def test_group_sizes_must_conserve_rows():
    x = np.ones((4, 1), dtype=np.float32)
    y = np.array([0, 1, 2, 3])
    cohort = prepare_ranking_cohort(
        np.array([1, 1, 2, 2]), np.array([1, 2, 1, 2]), y, y >= 2, (2,)
    )
    with pytest.raises(ValueError, match="group sizes"):
        trainer.fit_ranker(object(), (x, y, np.array([3, 2])), x, cohort, 1)


def test_baseline_verification_rejects_changed_metrics_and_cohort():
    users = np.array([1, 1, 2, 2])
    movies = np.array([1, 2, 1, 2])
    grades = np.array([0, 3, 1, 2])
    cohort = prepare_ranking_cohort(users, movies, grades, grades >= 2, (2,))
    metrics = {name: ranking_metrics(cohort, grades) for name in RANKING_MODELS}
    metadata = {
        "validation_rows": 4,
        "sample_percentage": 1,
        "seed": 42,
        "feature_manifest_sha256": "features",
        "dataset_audit_sha256": "audit",
    }
    report = {
        **metadata,
        "status": "passed",
        "evaluation_partition": "validation",
        "test_evaluated": False,
        "unobserved_movies_included": False,
        "cutoffs": [2],
        "duckdb_version": duckdb.__version__,
        "validation_interactions": 4,
        "duplicate_candidate_rows_removed": 0,
        "cohort": cohort.diagnostics,
        "models": metrics,
    }
    trainer.verify_ranking_baseline(report, metadata, (2,), cohort, metrics)
    with pytest.raises(ValueError, match="differs"):
        trainer.verify_ranking_baseline(
            {**report, "validation_interactions": 5}, metadata, (2,), cohort, metrics
        )
    changed = dict(metrics)
    changed["random_seeded"] = {"2": {"ndcg": 0.1, "precision": 0.5, "recall": 1.0}}
    with pytest.raises(ValueError, match="metric differs"):
        trainer.verify_ranking_baseline(report, metadata, (2,), cohort, changed)


@pytest.mark.parametrize("name", trainer.MODEL_NAMES)
def test_real_ranker_fit(name):
    cfg = trainer.load_ranking_config()
    params = dict(cfg["models"][name], n_estimators=3)
    if name == "lightgbm_ranker":
        params["min_child_samples"] = 2
    else:
        params["min_child_weight"] = 1
    rng = np.random.default_rng(42)
    users = np.repeat(np.arange(8), 12)
    movies = np.tile(np.arange(12), 8)
    relevance = np.tile(np.array([0, 1, 2, 3] * 3), 8)
    x = rng.normal(size=(96, 4)).astype(np.float32)
    x[:, 0] = relevance
    keep, groups = trainer.informative_query_groups(users, movies, relevance)
    assert keep.all()
    cohort = prepare_ranking_cohort(users, movies, relevance, relevance >= 2, (5, 10))
    model = trainer.make_ranker(name, params, 42, 1)
    report = trainer.fit_ranker(model, (x, relevance, groups), x, cohort, 1)
    assert 0 <= report["metrics"]["10"]["ndcg"] <= 1.0 + 1e-12
