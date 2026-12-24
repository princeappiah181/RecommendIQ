"""Tests for label-free score fusion and paired user-level ranking diagnostics."""

import numpy as np
import pytest

from src.evaluation.ranking_diagnostics import (
    cold_user_ndcg,
    paired_ndcg_bootstrap,
    per_user_percentile,
    user_ndcg,
)
from src.evaluation.ranking_metrics import prepare_ranking_cohort, ranking_metrics
from src.models.compare_ranking import (
    derived_scores,
    regression_scores,
    validate_selection,
    verify_validation_source,
)
from src.models.dataset import FEATURE_COLUMNS
from src.models.residual_regression import feature_subset


def test_percentile_fusion_preserves_ties_and_is_group_local():
    users = np.array([1, 1, 1, 2, 2, 3])
    scores = np.array([2.0, 2.0, 4.0, -5.0, -10.0, 20.0])
    np.testing.assert_allclose(
        per_user_percentile(users, scores), [0.25, 0.25, 1.0, 1.0, 0.0, 0.5]
    )
    np.testing.assert_allclose(
        per_user_percentile(users, scores), per_user_percentile(users, scores * 9 + 2)
    )


def test_percentile_rejects_unsorted_users():
    with pytest.raises(ValueError, match="sorted"):
        per_user_percentile(np.array([2, 1]), np.array([0.1, 0.9]))


def test_per_user_ndcg_matches_macro_average_with_ties():
    users = np.repeat([1, 2], 3)
    movies = np.tile([1, 2, 3], 2)
    relevance = np.array([0, 2, 3, 3, 1, 0])
    cohort = prepare_ranking_cohort(users, movies, relevance, relevance >= 2, (2, 3))
    scores = np.array([0, 1, 1, 1, 1, 1], dtype=float)
    for k in (2, 3):
        expected = ranking_metrics(cohort, scores)[str(k)]["ndcg"]
        assert user_ndcg(cohort, scores, k).mean() == pytest.approx(expected)


def test_ndcg_bootstrap_is_reproducible_and_paired():
    baseline = np.array([0.2, 0.5, 0.6])
    prediction = baseline + 0.1
    result = paired_ndcg_bootstrap(baseline, prediction, repetitions=100)
    assert result == paired_ndcg_bootstrap(baseline, prediction, repetitions=100)
    assert result["delta"] == pytest.approx(0.1)
    assert result["ci95_lower"] == pytest.approx(0.1)
    assert result["ci95_upper"] == pytest.approx(0.1)
    same = paired_ndcg_bootstrap(baseline, baseline, repetitions=100)
    assert same["delta"] == same["ci95_lower"] == same["ci95_upper"] == 0


def test_cold_user_diagnostics_keep_original_eligible_users():
    users = np.repeat([1, 2], 3)
    movies = np.tile([1, 2, 3], 2)
    grades = np.array([0, 2, 3, 3, 1, 0])
    cohort = prepare_ranking_cohort(users, movies, grades, grades >= 2, (2,))
    summary = cold_user_ndcg(cohort, np.array([0.7, 0.4]), np.array([0, 0, 0, 1, 1, 1]))
    assert summary["warm_users"] == {"eligible_users": 1, "ndcg": 0.7}
    assert summary["cold_users"] == {"eligible_users": 1, "ndcg": 0.4}
    with pytest.raises(ValueError, match="frozen"):
        cold_user_ndcg(cohort, np.array([0.7, 0.4]), np.array([0, 0, 1, 1, 1, 1]))


def test_cold_ranker_routing_and_fusions():
    users = np.array([1, 1, 2, 2])
    cold = np.array([0, 0, 1, 1])
    movie = np.array([0.4, 0.9, 0.2, 0.8])
    residual = np.array([4.0, 2.0, 3.0, 4.0])
    preference = np.array([0.9, 0.1, 0.3, 0.8])
    lgbm = np.array([4.0, -6.0, 9.0, 3.0])
    xgb = np.array([2.0, 5.0, 8.0, 2.0])
    result = derived_scores(users, cold, movie, residual, preference, lgbm, xgb)
    np.testing.assert_array_equal(result["gated_xgboost_ranker"], [2.0, 5.0, 0.2, 0.8])
    np.testing.assert_array_equal(
        result["gated_lightgbm_ranker"], [4.0, -6.0, 0.2, 0.8]
    )
    np.testing.assert_allclose(result["fusion_rating_preference"], [1, 0, 0, 1])
    np.testing.assert_allclose(
        result["fusion_rating_preference_ranker"], [2 / 3, 1 / 3, 1 / 3, 2 / 3]
    )


def test_residual_scoring_uses_subset_only_for_warm_users():
    columns, indices = feature_subset("history_affinity")
    x = np.tile(np.arange(len(FEATURE_COLUMNS)), (4, 1)).astype(np.float32)
    base = np.array([3.0, 4.8, 2.5, 1.0])
    cold = np.array([0, 0, 1, 1])

    class FakeModel:
        def predict(self, matrix):
            np.testing.assert_array_equal(matrix, x[np.ix_([0, 1], indices)])
            return np.array([0.5, 1.0])

    scores = regression_scores(
        x, base, cold, {"feature_columns": columns, "estimator": FakeModel()}
    )
    np.testing.assert_array_equal(scores, [3.5, 5.0, 2.5, 1.0])


def test_source_and_selection_provenance_guards():
    metadata = {
        "sample_percentage": 10,
        "seed": 42,
        "validation_rows": 10,
        "feature_manifest_sha256": "f",
        "dataset_audit_sha256": "a",
    }
    source = {
        **metadata,
        "status": "passed",
        "evaluation_partition": "validation",
        "test_evaluated": False,
    }
    verify_validation_source(source, metadata)
    with pytest.raises(ValueError, match="does not match"):
        verify_validation_source({**source, "test_evaluated": True}, metadata)
    selection = {
        **metadata,
        "status": "selected_on_validation",
        "task": "rating_regression",
        "test_evaluated": False,
    }
    validate_selection(selection, metadata, "rating_regression")
    with pytest.raises(ValueError, match="does not match"):
        validate_selection(
            {**selection, "dataset_audit_sha256": "wrong"},
            metadata,
            "rating_regression",
        )
