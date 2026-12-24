"""Tests for the audited classifier runner and probability diagnostics."""

import hashlib
import json

import duckdb
import joblib
import numpy as np
import pytest

from src.evaluation.baseline_metrics import classification_metrics
from src.evaluation.classification_diagnostics import (
    calibration_summary,
    classification_cohorts,
    probability_vectors,
)
from src.models import train_classification as trainer
from src.models.baselines import CLASSIFICATION_MODELS, prediction_sql
from src.models.dataset import FEATURE_COLUMNS
from src.models.training_data import supervised_sql


def test_calibration_bins_conserve_rows_and_include_one():
    result = calibration_summary([0, 1, 0, 1], [0, 1, 0.2, 0.8], 5)
    assert sum(item["rows"] for item in result["bins"]) == 4
    assert result["bins"][0]["rows"] == 1
    assert result["bins"][-1]["rows"] == 2
    assert result["bins"][2]["mean_probability"] is None
    assert result["expected_calibration_error"] == pytest.approx(0.1)


def test_well_calibrated_constant_probabilities():
    result = calibration_summary([0, 1, 0, 1], [0.5] * 4)
    assert result["expected_calibration_error"] == 0


@pytest.mark.parametrize(
    ("y", "p"),
    [
        ([0, 2], [0.1, 0.9]),
        ([0, 1], [-0.1, 0.9]),
        ([0, 1], [0.1, 1.1]),
        ([0, 1], [0.1, np.nan]),
        ([0], [0.1, 0.9]),
        ([], []),
        (np.ma.array([0, 1], mask=[False, True]), [0.1, 0.9]),
    ],
)
def test_invalid_probability_vectors(y, p):
    with pytest.raises(ValueError):
        probability_vectors(y, p)


def test_cohort_partition_and_undefined_auc():
    result = classification_cohorts(
        [0, 1, 1, 0],
        [0.1, 0.9, 0.8, 0.2],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
    )
    assert sum(item["rows"] for item in result.values()) == 4
    assert result["warm_user_warm_movie"]["metrics"]["roc_auc"] == 1
    assert result["cold_user_warm_movie"]["metrics"]["roc_auc"] is None
    assert result["warm_user_cold_movie"]["metrics"] is None


def test_invalid_cohort_flags():
    with pytest.raises(ValueError, match="Cold-start"):
        classification_cohorts([0, 1], [0.2, 0.9], [0, 2], [0, 1])


class ReversedClasses:
    classes_ = np.array([1, 0])

    def predict_proba(self, matrix):
        return np.tile([0.8, 0.2], (len(matrix), 1))


def test_positive_probability_column_is_resolved_by_label():
    result = trainer.positive_probabilities(ReversedClasses(), np.ones((4, 2)))
    np.testing.assert_allclose(result, [0.8] * 4)


def test_invalid_classifier_probabilities():
    class InvalidClassifier:
        classes_ = np.array([0, 1])

        def predict_proba(self, matrix):
            return np.tile([0.8, 0.8], (len(matrix), 1))

    with pytest.raises(ValueError, match="invalid probabilities"):
        trainer.positive_probabilities(InvalidClassifier(), np.zeros((2, 2)))


def test_logistic_training():
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]], dtype=np.float32)
    y = np.array([0, 0, 1, 1])
    settings = trainer.load_classification_config()
    estimator = trainer.make_classifier(
        "logistic_regression", settings["models"]["logistic_regression"], 42
    )
    context = {"user_is_cold": np.zeros(4), "movie_is_cold": np.zeros(4)}
    report = trainer.fit_and_evaluate(estimator, (x, y), (x, y), context, settings, 1)
    assert report["roc_auc"] == 1.0
    assert report["log_loss"] < np.log(2)
    assert report["convergence"]["iterations"] > 0


@pytest.mark.parametrize("name", ["lightgbm", "xgboost"])
def test_booster_probability_predictions(name):
    settings = trainer.load_classification_config()
    parameters = dict(settings["models"][name], n_estimators=3)
    if name == "lightgbm":
        parameters["min_child_samples"] = 2
    else:
        parameters["min_child_weight"] = 1
    rng = np.random.default_rng(42)
    x = rng.normal(size=(128, 3)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int32)
    estimator = trainer.make_classifier(name, parameters, 42, 1)
    estimator.fit(x, y)
    p = trainer.positive_probabilities(estimator, x)
    assert p.shape == (128,)
    assert np.all((0 <= p) & (p <= 1))


def test_supervised_projection_has_only_the_classification_target():
    sql = supervised_sql("validation_sample", "classification")
    projection = sql.split("FROM")[0]
    for column in ("rating", "relevance", "userId", "movieId", "timestamp"):
        assert f'"{column}"' not in projection
    assert '"liked"' in projection


def test_context_matches_original_sql():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE interactions AS SELECT * FROM (VALUES
                (2, 3, 10, 4.0, 1, 0, 0, 3, 3.5, 0.5, 2, 4.0, 0.8,
                 100, 3.5, 0.55, 1, 3.8, 0.7),
                (1, 2, 10, 2.0, 0, 1, 1, 0, 3.5, 0.5, 0, 3.5, 0.5,
                 100, 3.5, 0.55, 0, 3.5, 0.5)
            ) AS t(userId, movieId, timestamp, rating, liked, user_is_cold,
                movie_is_cold, user_rating_count, user_mean_rating,
                user_positive_ratio, movie_rating_count, movie_mean_rating,
                movie_positive_ratio, global_rating_count, global_mean_rating,
                global_positive_ratio, affinity_seen_genre_count,
                affinity_rating_weighted, affinity_positive_ratio)
        """)
        reference = con.execute(prediction_sql("interactions", 10)).fetchnumpy()
        result = con.execute(
            trainer.classification_context_sql("interactions", 10)
        ).fetchnumpy()
    assert list(result["liked"]) == [0, 1]
    order = np.argsort(reference["liked"])
    for name in CLASSIFICATION_MODELS:
        column = f"clf_{name}"
        np.testing.assert_allclose(result[column], reference[column][order])


def test_misaligned_context_rejected():
    x = np.zeros((2, len(FEATURE_COLUMNS)), dtype=np.float32)
    context = {
        "liked": np.array([1, 0]),
        "user_is_cold": np.zeros(2),
        "movie_is_cold": np.zeros(2),
    }
    with pytest.raises(ValueError, match="labels"):
        trainer.verify_context(context, x, np.array([0, 1]))


def test_runner_publishes_manifest_and_protects_existing_run(tmp_path, monkeypatch):
    settings = trainer.load_classification_config()
    settings["artifacts"]["directory"] = str(tmp_path / "artifacts")
    reports = tmp_path / "reports"
    reports.mkdir()
    config = {
        "sampling": {"seed": 42},
        "reports": {"directory": str(reports)},
        "resources": {"threads": 1},
    }
    x = np.zeros((4, len(FEATURE_COLUMNS)), dtype=np.float32)
    x[:, 0] = [-2, -1, 1, 2]
    y = np.array([0, 0, 1, 1], dtype=np.float32)
    arrays = {"train": (x, y), "validation": (x, y)}
    metadata = {
        "task": "classification",
        "sample_percentage": 1,
        "seed": 42,
        "train_rows": 4,
        "validation_rows": 4,
        "feature_manifest_sha256": "features",
        "dataset_audit_sha256": "audit",
        "matrix_size_mib": 0.001,
    }
    probabilities = np.full(4, 0.5)
    baseline = {
        "status": "passed",
        "evaluation_partition": "validation",
        "test_evaluated": False,
        "classification_threshold": 0.5,
        "smoothing_strength": 10.0,
        "classification": {
            name: classification_metrics(y, probabilities)
            for name in CLASSIFICATION_MODELS
        },
        **metadata,
    }
    (reports / "baselines_001pct.json").write_text(json.dumps(baseline))
    context = {
        "liked": y,
        "user_is_cold": np.zeros(4),
        "movie_is_cold": np.zeros(4),
        **{f"clf_{name}": probabilities for name in CLASSIFICATION_MODELS},
    }

    def load_arrays(_config, percentage, task, _budget):
        assert (percentage, task) == (1, "classification")
        return arrays, metadata

    def load_context(*_args):
        return context

    monkeypatch.setattr(trainer, "load_supervised_samples", load_arrays)
    monkeypatch.setattr(trainer, "load_validation_context", load_context)
    report, directory = trainer.train_classification(
        config, settings, 1, "classification_test", ("logistic_regression",)
    )
    assert report["test_evaluated"] is False
    assert report["best_trainable_model"] == "logistic_regression"
    assert json.loads((directory / "manifest.json").read_text()) == report
    result = report["models"]["logistic_regression"]
    path = directory / result["artifact"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == result["artifact_sha256"]
    bundle = joblib.load(path)
    assert bundle["feature_columns"] == FEATURE_COLUMNS
    assert bundle["positive_class"] == 1
    with pytest.raises(FileExistsError):
        trainer.train_classification(
            config, settings, 1, "classification_test", ("logistic_regression",)
        )


def test_baseline_threshold_mismatch_rejected():
    with pytest.raises(ValueError, match="threshold"):
        trainer.verify_classification_baselines(
            {"classification_threshold": 0.6}, np.array([0, 1]), {}, {"threshold": 0.5}
        )


def test_baseline_metric_mismatch_rejected():
    y = np.array([0, 1])
    p = np.array([0.1, 0.9])
    context = {
        "user_is_cold": np.zeros(2),
        "movie_is_cold": np.zeros(2),
        **{f"clf_{name}": p for name in CLASSIFICATION_MODELS},
    }
    recorded = {name: classification_metrics(y, p) for name in CLASSIFICATION_MODELS}
    recorded["global_rate"]["roc_auc"] = 0.5
    report = {"classification_threshold": 0.5, "classification": recorded}
    with pytest.raises(ValueError, match="Baseline metric differs"):
        trainer.verify_classification_baselines(
            report, y, context, {"threshold": 0.5, "calibration_bins": 10}
        )
