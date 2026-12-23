"""Tests for cold-user routing and strictly historical residual targets."""

import numpy as np
import pytest

from src.models.dataset import FEATURE_COLUMNS, FEATURE_GROUPS
from src.models.residual_regression import (
    evaluate_policy,
    feature_subset,
    fit_warm_residual,
    gated_predictions,
)


@pytest.mark.parametrize(
    ("name", "size"),
    [
        ("history_only", 21),
        ("history_content", 49),
        ("history_affinity", 36),
        ("all_features", 64),
    ],
)
def test_feature_ablation_contract(name, size):
    columns, indices = feature_subset(name)
    assert len(columns) == size
    assert tuple(FEATURE_COLUMNS[index] for index in indices) == columns
    assert set(FEATURE_GROUPS["historical"]) <= set(columns)


def test_cold_user_fallback_and_clipping():
    base = np.array([2.0, 3.0, 4.0, 4.5])
    predictions = gated_predictions(base, [-2, 9, 6, 1], [0, 0, 1, 1])
    np.testing.assert_array_equal(predictions, [0.5, 5.0, 4.0, 4.5])


def test_reject_invalid_cold_flag():
    with pytest.raises(ValueError, match="Invalid"):
        gated_predictions([3.0], [4.0], [2])


def test_fit_uses_only_warm_training_rows_and_residual_targets():
    class RecordingEstimator:
        def fit(self, x, y):
            self.x = x.copy()
            self.y = y.copy()

        def predict(self, x):
            self.validation = x.copy()
            return np.full(len(x), 1.0)

    x_train = np.arange(4 * 64, dtype=np.float32).reshape(4, 64)
    y_train = np.array([4.0, 3.0, 5.0, 2.0], dtype=np.float32)
    x_val = np.arange(3 * 64, dtype=np.float32).reshape(3, 64)
    y_val = np.array([3.0, 4.0, 5.0], dtype=np.float32)
    train_context = {
        "user_is_cold": np.array([1, 0, 0, 1]),
        "baseline_prediction": np.array([2.0, 2.5, 4.0, 3.0]),
    }
    val_context = {
        "user_is_cold": np.array([0, 1, 0]),
        "baseline_prediction": np.array([3.0, 2.0, 4.5]),
    }
    estimator = RecordingEstimator()
    selected = np.array([0, 2, 4])
    predictions, timing = fit_warm_residual(
        estimator,
        (x_train, y_train),
        (x_val, y_val),
        train_context,
        val_context,
        selected,
        1,
    )
    np.testing.assert_array_equal(estimator.x, x_train[np.ix_([1, 2], selected)])
    np.testing.assert_allclose(estimator.y, [0.5, 1.0])
    np.testing.assert_array_equal(estimator.validation, x_val[np.ix_([0, 2], selected)])
    np.testing.assert_allclose(predictions, [4.0, 2.0, 5.0])
    assert timing["warm_train_rows"] == timing["warm_validation_rows"] == 2


def test_evaluation_requires_exact_cold_predictions():
    y = np.array([4.0, 2.0, 3.0, 5.0])
    base = np.array([3.5, 3.0, 2.5, 4.5])
    ctx = {
        "userId": np.array([1, 2, 3, 4]),
        "user_is_cold": np.array([0, 1, 0, 1]),
        "movie_is_cold": np.array([0, 0, 1, 1]),
    }
    candidate = gated_predictions(base, y, ctx["user_is_cold"])
    report = evaluate_policy(y, base, candidate, ctx, repetitions=100, seed=42)
    assert report["cold_user_baseline_preserved"] is True
    assert report["warm_user_metrics"]["rmse"] == 0
    assert report["rmse_improvement_pct"] > 0
    with pytest.raises(ValueError, match="Cold-user predictions"):
        evaluate_policy(y, base, y, ctx, repetitions=100, seed=42)
