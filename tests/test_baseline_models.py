"""Regression tests for statistical baselines and evaluation metrics."""

import json

import duckdb
import numpy as np
import pytest

from src.evaluation.baseline_metrics import classification_metrics, regression_metrics
from src.models.baselines import matching_audit, prediction_sql, validate_settings
from src.models.dataset import CONTRACT_VERSION


def test_regression_metric_values():
    metrics = regression_metrics([1.0, 3.0, 5.0], [2.0, 3.0, 4.0])
    assert metrics["rmse"] == pytest.approx(np.sqrt(2 / 3))
    assert metrics["mae"] == pytest.approx(2 / 3)
    assert metrics["r2"] == pytest.approx(0.75)
    assert metrics["mean_error_predicted_minus_actual"] == 0.0


def test_constant_target_r_squared():
    assert regression_metrics([3.0, 3.0], [3.0, 3.5])["r2"] is None


def test_perfect_binary_prediction():
    metrics = classification_metrics([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0])
    for name in (
        "roc_auc",
        "average_precision",
        "accuracy",
        "f1",
        "precision",
        "recall",
    ):
        assert metrics[name] == pytest.approx(1.0)
    assert metrics["brier_score"] == 0.0
    assert metrics["log_loss"] == pytest.approx(0.0, abs=1e-12)


def test_constant_binary_probability():
    metrics = classification_metrics([0, 1, 0, 1], [0.5] * 4)
    assert metrics["roc_auc"] == pytest.approx(0.5)
    assert metrics["average_precision"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == 1.0
    assert metrics["brier_score"] == 0.25
    assert metrics["log_loss"] == pytest.approx(np.log(2))


def test_one_class_auc_undefined():
    metrics = classification_metrics([1, 1], [0.2, 0.6])
    assert metrics["roc_auc"] is None
    assert metrics["average_precision"] is None


@pytest.mark.parametrize(
    ("actual", "predicted"),
    [([3.0], [float("nan")]), ([3.0], [6.0]), ([3.0, 4.0], [3.0])],
)
def test_reject_invalid_ratings(actual, predicted):
    with pytest.raises(ValueError):
        regression_metrics(actual, predicted)


@pytest.mark.parametrize(
    ("actual", "probability"),
    [([2], [0.4]), ([1], [1.1]), ([1], [float("nan")])],
)
def test_reject_invalid_binary_inputs(actual, probability):
    with pytest.raises(ValueError):
        classification_metrics(actual, probability)


@pytest.mark.parametrize(
    ("alpha", "threshold"), [(0, 0.5), (10, 1.0), (float("nan"), 0.5)]
)
def test_invalid_settings(alpha, threshold):
    with pytest.raises(ValueError):
        validate_settings(alpha, threshold)


@pytest.fixture
def connection():
    with duckdb.connect() as con:
        # Identical features with different current targets, plus a cold row.
        con.execute("""
            CREATE TABLE validation_fixture AS
            SELECT * FROM (VALUES
                (4.0, 1, 0, 0, 2, 3.0, 0.4, 10, 4.0, 0.8, 30, 2.0, 0.2, 4.2, 0.75),
                (1.0, 0, 0, 0, 2, 3.0, 0.4, 10, 4.0, 0.8, 30, 2.0, 0.2, 4.2, 0.75),
                (3.0, 0, 1, 1, 0, 3.0, 0.4, 0, 2.75, 0.5, 0, 2.75, 0.5, 2.75, 0.5)
            ) AS t(
                rating, liked, user_is_cold, movie_is_cold, affinity_seen_genre_count,
                global_mean_rating, global_positive_ratio, user_rating_count,
                user_mean_rating, user_positive_ratio, movie_rating_count,
                movie_mean_rating, movie_positive_ratio, affinity_rating_weighted,
                affinity_positive_ratio
            )
        """)
        yield con


def test_baseline_predictions(connection):
    result = connection.execute(prediction_sql("validation_fixture", 10.0)).fetchnumpy()
    warm = np.flatnonzero(result["rating"] == 4.0)[0]
    assert result["reg_global_mean"][warm] == 3.0
    assert result["reg_user_mean_shrunk"][warm] == 3.5
    assert result["reg_movie_mean_shrunk"][warm] == 2.25
    assert result["reg_user_movie_bias"][warm] == 2.75
    assert result["reg_genre_affinity"][warm] == 4.2
    assert result["clf_user_rate_shrunk"][warm] == pytest.approx(0.6)
    assert result["clf_movie_rate_shrunk"][warm] == pytest.approx(0.25)
    assert result["clf_user_movie_average"][warm] == pytest.approx(0.425)
    assert result["clf_genre_affinity"][warm] == 0.75


def test_current_target_invariance(connection):
    result = connection.execute(prediction_sql("validation_fixture", 10.0)).fetchnumpy()
    left = np.flatnonzero(result["rating"] == 4.0)[0]
    right = np.flatnonzero(result["rating"] == 1.0)[0]
    for name, values in result.items():
        if name.startswith(("reg_", "clf_")):
            assert values[left] == values[right]


def test_cold_start_falls_back_to_global(connection):
    result = connection.execute(prediction_sql("validation_fixture", 10.0)).fetchnumpy()
    cold = np.flatnonzero(result["user_is_cold"] == 1)[0]
    for name, values in result.items():
        if name.startswith("reg_"):
            assert values[cold] == pytest.approx(3.0)
        elif name.startswith("clf_"):
            assert values[cold] == pytest.approx(0.4)


def test_matching_audit_rejects_stale_manifest(tmp_path):
    path = tmp_path / "dataset_audit_010pct.json"
    content = {
        "status": "passed",
        "contract_version": CONTRACT_VERSION,
        "sample_percentage": 10,
        "seed": 42,
        "feature_manifest_sha256": "old",
        "duckdb_version": duckdb.__version__,
        "partitions": {
            "validation": {
                "sample_rows": 3,
                "invalid_feature_rows": 0,
                "invalid_target_or_metadata_rows": 0,
            }
        },
    }
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        matching_audit(tmp_path, 10, 42, "new")
    saved_path, report = matching_audit(tmp_path, 10, 42, "old")
    assert saved_path == path
    assert report == content
