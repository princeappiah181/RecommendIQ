"""Tests for explicit training inputs and reproducible regression estimators."""

import json

import duckdb
import joblib
import numpy as np
import pytest

from src.models.dataset import DATASET_SCHEMA, FEATURE_COLUMNS, TARGET_COLUMNS
from src.models.train_regression import (
    bounded_predictions,
    fit_and_evaluate,
    make_regressor,
)
from src.models.training_data import (
    load_matrix,
    matrix_size_mib,
    supervised_sql,
    verify_baseline_report,
)

RIDGE = {
    "alpha": 10.0,
    "solver": "lsqr",
    "tolerance": 0.0001,
    "max_iter": 100,
}
HISTOGRAM = {
    "learning_rate": 0.08,
    "max_iter": 5,
    "max_leaf_nodes": 5,
    "min_samples_leaf": 5,
    "l2_regularization": 1.0,
    "max_bins": 32,
}


def test_matrix_size():
    assert matrix_size_mib(1024) == (65 * 4 / 1024)


def test_supervised_projection_excludes_other_targets():
    query = supervised_sql("source", "regression")
    assert 'CAST("rating" AS FLOAT)' in query
    for target in TARGET_COLUMNS:
        if target != "rating":
            assert f'CAST("{target}"' not in query
    for key in ("userId", "movieId", "timestamp"):
        assert f'CAST("{key}"' not in query


@pytest.fixture
def connection():
    with duckdb.connect() as con:
        values = {
            "userId": "10 - i",
            "movieId": "i",
            "timestamp": "100 + i",
            "rating": "1.0 + i * 0.5",
            "liked": "0",
            "relevance": "0",
            "user_rating_count": "i",
        }
        columns = ", ".join(
            f'CAST({values.get(name, "0")} AS {dtype}) AS "{name}"'
            for name, dtype in DATASET_SCHEMA
        )
        con.execute(f"CREATE TABLE source AS SELECT {columns} FROM range(5) t(i)")
        yield con


def test_float32_matrix_order_and_label_alignment(connection):
    matrix, y = load_matrix(connection, "source", "regression", 5)
    assert matrix.shape == (5, 64)
    assert matrix.dtype == y.dtype == np.float32
    np.testing.assert_array_equal(matrix[:, 0], [4, 3, 2, 1, 0])
    np.testing.assert_array_equal(y, [3, 2.5, 2, 1.5, 1])


def test_sample_size_mismatch(connection):
    with pytest.raises(ValueError, match="row count"):
        load_matrix(connection, "source", "regression", 4)


def test_missing_model_input_rejected(connection):
    connection.execute("UPDATE source SET user_rating_count = NULL")
    with pytest.raises(ValueError, match="Masked|Invalid"):
        load_matrix(connection, "source", "regression", 5)


@pytest.fixture
def arrays():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(160, len(FEATURE_COLUMNS))).astype(np.float32)
    y = np.clip(3.0 + x[:, 0] * 0.5 - x[:, 1] * 0.2, 0.5, 5.0).astype(np.float32)
    return (x[:120], y[:120]), (x[120:], y[120:])


@pytest.mark.parametrize(
    ("name", "parameters"),
    [("ridge", RIDGE), ("histogram_gradient_boosting", HISTOGRAM)],
)
def test_fit_evaluate_and_deterministic_prediction(name, parameters, arrays):
    train, validation = arrays
    estimator = make_regressor(name, parameters, 42)
    metrics = fit_and_evaluate(estimator, train, validation, 1)
    assert np.isfinite(metrics["rmse"])
    assert metrics["rmse"] >= 0.0
    assert metrics["mae"] >= 0.0
    assert 0 <= metrics["clipped_prediction_fraction"] <= 1
    second = make_regressor(name, parameters, 42)
    fit_and_evaluate(second, train, validation, 1)
    first_predictions, _ = bounded_predictions(estimator, validation[0])
    second_predictions, _ = bounded_predictions(second, validation[0])
    np.testing.assert_allclose(first_predictions, second_predictions, rtol=1e-6)


def test_ridge_preprocessing_uses_training_only(arrays):
    train, validation = arrays
    estimator = make_regressor("ridge", RIDGE, 42)
    fit_and_evaluate(estimator, train, validation, 1)
    np.testing.assert_allclose(
        estimator.named_steps["scaler"].mean_,
        train[0].mean(axis=0, dtype=np.float64),
        rtol=1e-6,
    )


def test_histogram_disables_internal_random_validation():
    assert (
        make_regressor("histogram_gradient_boosting", HISTOGRAM, 42).early_stopping
        is False
    )


def test_prediction_bounds():
    class Estimator:
        def predict(self, matrix):
            return np.array([-1.0, 3.0, 6.0])

    predictions, fraction = bounded_predictions(Estimator(), np.zeros((3, 64)))
    np.testing.assert_array_equal(predictions, [0.5, 3.0, 5.0])
    assert fraction == pytest.approx(2 / 3)


def test_serialization_roundtrip(tmp_path, arrays):
    train, validation = arrays
    estimator = make_regressor("ridge", RIDGE, 42)
    fit_and_evaluate(estimator, train, validation, 1)
    path = tmp_path / "model.joblib"
    joblib.dump(estimator, path)
    restored = joblib.load(path)
    np.testing.assert_allclose(
        bounded_predictions(estimator, validation[0])[0],
        bounded_predictions(restored, validation[0])[0],
    )


def test_matching_baseline_provenance(tmp_path):
    path = tmp_path / "baselines.json"
    metadata = {
        "sample_percentage": 10,
        "seed": 42,
        "validation_rows": 20,
        "feature_manifest_sha256": "feature",
        "dataset_audit_sha256": "audit",
    }
    baseline = {
        **metadata,
        "status": "passed",
        "evaluation_partition": "validation",
        "test_evaluated": False,
    }
    path.write_text(json.dumps(baseline), encoding="utf-8")
    assert verify_baseline_report(path, metadata) == baseline
    with pytest.raises(ValueError, match="does not match"):
        verify_baseline_report(path, {**metadata, "validation_rows": 21})
