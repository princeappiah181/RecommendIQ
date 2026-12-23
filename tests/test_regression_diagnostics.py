"""Tests for paired validation uncertainty and model-artifact diagnostics."""

import hashlib

import joblib
import numpy as np
import pytest
import sklearn

from src.evaluation.regression_diagnostics import cohort_metrics, paired_user_bootstrap
from src.models.dataset import FEATURE_COLUMNS
from src.models.diagnose_regression import (
    gain_importance,
    load_local_estimator,
    validate_experiment,
)


def test_equal_predictions_have_zero_paired_intervals():
    y = [1.0, 2.0, 3.0, 4.0]
    baseline = [2.0, 2.5, 3.0, 3.5]
    report = paired_user_bootstrap(y, baseline, baseline, [1, 1, 2, 3], repetitions=100)
    assert report["users"] == 3
    for metric in ("rmse", "mae"):
        assert report[metric]["delta"] == 0
        assert report[metric]["ci95_lower"] == 0
        assert report[metric]["ci95_upper"] == 0
        assert report[metric]["interval_excludes_zero"] is False


def test_perfect_model_improves_over_constant_error():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    report = paired_user_bootstrap(y, y + 0.5, y, [1, 1, 2, 3], repetitions=100)
    for metric in ("rmse", "mae"):
        assert report[metric]["delta"] == pytest.approx(-0.5)
        assert report[metric]["ci95_lower"] == pytest.approx(-0.5)
        assert report[metric]["ci95_upper"] == pytest.approx(-0.5)


def test_bootstrap_is_seeded_and_interaction_weighted():
    y = [1.0, 2.0, 3.0, 4.0]
    baseline = [1.0, 2.0, 3.0, 3.0]
    predicted = [2.0, 3.0, 4.0, 4.0]
    arguments = (y, baseline, predicted, [1, 1, 1, 2])
    first = paired_user_bootstrap(*arguments, repetitions=100, seed=43)
    second = paired_user_bootstrap(*arguments, repetitions=100, seed=43)
    assert first == second
    assert first["rmse"]["delta"] == pytest.approx(np.sqrt(0.75) - 0.5)
    assert first["mae"]["delta"] == pytest.approx(0.75 - 0.25)


def test_one_user_is_rejected():
    with pytest.raises(ValueError, match="two users"):
        paired_user_bootstrap([3, 4], [1, 2], [3, 4], [1, 1], repetitions=100)


def test_mutually_exclusive_cohorts():
    y = np.array([2.0, 3.0, 4.0])
    report = cohort_metrics(
        y,
        y + 0.5,
        y,
        np.array([1, 1, 2]),
        np.array([0, 0, 1]),
        np.array([0, 1, 0]),
    )
    assert sum(item["rows"] for item in report.values()) == 3
    assert report["warm_user_warm_movie"]["rmse_delta"] == -0.5
    assert report["warm_user_cold_movie"]["rmse_delta"] == -0.5
    assert report["cold_user_warm_movie"]["rmse_delta"] == -0.5
    assert report["cold_user_cold_movie"]["rows"] == 0
    assert "model" not in report["cold_user_cold_movie"]


def test_verify_model_artifact_before_loading(tmp_path):
    path = tmp_path / "model.joblib"
    bundle = {
        "model_name": "model",
        "estimator": "trusted-test-estimator",
        "task": "regression",
        "feature_columns": FEATURE_COLUMNS,
        "prediction_bounds": (0.5, 5.0),
        "scikit_learn_version": sklearn.__version__,
    }
    joblib.dump(bundle, path)
    model_report = {
        "artifact": path.name,
        "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    assert load_local_estimator(tmp_path, "model", model_report) == bundle["estimator"]
    path.write_bytes(b"not the original model")
    with pytest.raises(ValueError, match="checksum"):
        load_local_estimator(tmp_path, "model", model_report)


def test_experiment_provenance_must_match():
    metadata = {
        "sample_percentage": 10,
        "seed": 42,
        "validation_rows": 3,
        "feature_manifest_sha256": "manifest",
        "dataset_audit_sha256": "audit",
    }
    report = {
        **metadata,
        "status": "passed",
        "evaluation_partition": "validation",
        "test_evaluated": False,
        "feature_columns": list(FEATURE_COLUMNS),
        "baseline": {"report_sha256": "benchmark"},
    }
    validate_experiment(report, metadata, "benchmark")
    with pytest.raises(ValueError, match="does not match"):
        validate_experiment(report, metadata, "stale")


def test_normalized_group_gain():
    class Booster:
        def feature_importance(self, importance_type):
            assert importance_type == "gain"
            return np.ones(64)

    class Estimator:
        booster_ = Booster()

    report = gain_importance("lightgbm", Estimator())
    assert report["feature_groups"] == pytest.approx(
        {
            "historical": 21 / 64,
            "content": 28 / 64,
            "affinity": 15 / 64,
        }
    )
    assert sum(report["features"].values()) == pytest.approx(1.0)
