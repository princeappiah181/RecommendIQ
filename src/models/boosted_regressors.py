"""CPU gradient-boosting estimators for the shared regression experiment runner."""

from importlib.metadata import version
from pathlib import Path
from typing import Any

BOOSTED_MODEL_NAMES = ("lightgbm", "xgboost")


def make_boosted_regressor(
    name: str, parameters: dict[str, Any], seed: int, threads: int
) -> Any:
    """Build a CPU-only model with fixed settings and no validation-label fitting."""
    if threads < 1:
        raise ValueError("Thread count must be positive.")
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            objective="regression",
            boosting_type="gbdt",
            n_estimators=parameters["n_estimators"],
            learning_rate=parameters["learning_rate"],
            num_leaves=parameters["num_leaves"],
            min_child_samples=parameters["min_child_samples"],
            reg_lambda=parameters["reg_lambda"],
            colsample_bytree=parameters["colsample_bytree"],
            max_bin=parameters["max_bin"],
            device_type="cpu",
            deterministic=True,
            force_col_wise=True,
            random_state=seed,
            n_jobs=threads,
            verbosity=-1,
        )
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            objective="reg:squarederror",
            n_estimators=parameters["n_estimators"],
            learning_rate=parameters["learning_rate"],
            max_depth=parameters["max_depth"],
            min_child_weight=parameters["min_child_weight"],
            reg_lambda=parameters["reg_lambda"],
            subsample=parameters["subsample"],
            colsample_bytree=parameters["colsample_bytree"],
            max_bin=parameters["max_bin"],
            tree_method="hist",
            device="cpu",
            eval_metric="rmse",
            random_state=seed,
            n_jobs=threads,
            verbosity=0,
        )
    raise ValueError(f"Unknown boosted regression model: {name}")


def estimator_library(name: str) -> dict[str, str]:
    """Identify the package version used to serialize the estimator."""
    package = name if name in BOOSTED_MODEL_NAMES else "scikit-learn"
    return {"package": package, "version": version(package)}


def save_native_booster(name: str, estimator: Any, directory: Path) -> Path | None:
    """Save an additional native-format artifact for external predictors."""
    if name == "lightgbm":
        path = directory / "lightgbm.txt"
        estimator.booster_.save_model(str(path))
        return path
    if name == "xgboost":
        path = directory / "xgboost.ubj"
        estimator.save_model(str(path))
        return path
    return None
