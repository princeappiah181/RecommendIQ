"""Test advanced estimator integration and native-format serialization."""

import numpy as np
import pytest

from src.models.boosted_regressors import estimator_library, save_native_booster
from src.models.train_regression import (
    bounded_predictions,
    fit_and_evaluate,
    load_regression_config,
    make_regressor,
)


@pytest.mark.parametrize("name", ["lightgbm", "xgboost"])
def test_booster_fit_and_native_serialization(name, tmp_path):
    config = load_regression_config("configs/regression_boosting.yaml")
    parameters = {**config["models"][name], "n_estimators": 5}
    model = make_regressor(name, parameters, seed=42, threads=1)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(200, 64)).astype(np.float32)
    y = np.clip(3.0 + 0.5 * x[:, 0], 0.5, 5.0).astype(np.float32)
    metrics = fit_and_evaluate(model, (x[:160], y[:160]), (x[160:], y[160:]), 1)
    assert np.isfinite(metrics["rmse"])
    assert metrics["rmse"] >= 0.0
    assert model.get_params()["n_jobs"] == 1
    assert estimator_library(name)["package"] == name
    assert estimator_library(name)["version"]
    path = save_native_booster(name, model, tmp_path)
    assert path is not None and path.is_file() and path.stat().st_size > 0

    predictions, _ = bounded_predictions(model, x[160:])
    if name == "lightgbm":
        from lightgbm import Booster

        native_predictions = Booster(model_file=str(path)).predict(x[160:])
    else:
        from xgboost import XGBRegressor

        restored = XGBRegressor()
        restored.load_model(str(path))
        native_predictions = restored.predict(x[160:])
    np.testing.assert_allclose(
        predictions,
        np.clip(native_predictions, 0.5, 5.0),
        rtol=1e-6,
        atol=1e-6,
    )


def test_original_regression_configuration_still_supported():
    config = load_regression_config("configs/regression.yaml")
    assert set(config["models"]) == {"ridge", "histogram_gradient_boosting"}
    assert make_regressor("ridge", config["models"]["ridge"], 42) is not None
