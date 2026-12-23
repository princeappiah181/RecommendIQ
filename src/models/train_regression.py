"""Train and evaluate reproducible rating-prediction models."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import sklearn
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.evaluation.baseline_metrics import regression_metrics
from src.features.resources import peak_memory_mib
from src.models.boosted_regressors import (
    BOOSTED_MODEL_NAMES,
    estimator_library,
    make_boosted_regressor,
    save_native_booster,
)
from src.models.dataset import FEATURE_COLUMNS, load_model_config, validate_sampling
from src.models.prepare import write_report
from src.models.training_data import load_supervised_samples, verify_baseline_report
from src.utils.config import resolve_path

MODEL_NAMES = ("ridge", "histogram_gradient_boosting") + BOOSTED_MODEL_NAMES


def load_regression_config(
    path: str | Path = "configs/regression.yaml",
) -> dict[str, Any]:
    """Load fixed model parameters independently of the dataset configuration."""
    with resolve_path(path).open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    if not isinstance(document, dict) or not isinstance(
        document.get("regression"), dict
    ):
        raise TypeError("Missing regression configuration mapping.")
    config = document["regression"]
    if config.get("version") != "1.0.0":
        raise ValueError("Unsupported regression configuration version.")
    configured = set(config["models"])
    if not configured or not configured <= set(MODEL_NAMES):
        raise ValueError("Regression configuration contains unsupported models.")
    return config


def make_regressor(
    name: str, parameters: dict[str, Any], seed: int, threads: int = 2
) -> Any:
    """Build fresh estimators; no preprocessing is fitted on validation."""
    if name == "ridge":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    Ridge(
                        alpha=parameters["alpha"],
                        solver=parameters["solver"],
                        tol=parameters["tolerance"],
                        max_iter=parameters["max_iter"],
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "histogram_gradient_boosting":
        return HistGradientBoostingRegressor(
            learning_rate=parameters["learning_rate"],
            max_iter=parameters["max_iter"],
            max_leaf_nodes=parameters["max_leaf_nodes"],
            min_samples_leaf=parameters["min_samples_leaf"],
            l2_regularization=parameters["l2_regularization"],
            max_bins=parameters["max_bins"],
            early_stopping=False,
            random_state=seed,
        )
    if name in BOOSTED_MODEL_NAMES:
        return make_boosted_regressor(name, parameters, seed, threads)
    raise ValueError(f"Unknown regression model: {name}")


def bounded_predictions(estimator: Any, matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Clip rating predictions, while recording how often clipping was necessary."""
    raw = np.asarray(estimator.predict(matrix), dtype=np.float64)
    if raw.shape != (len(matrix),) or not np.isfinite(raw).all():
        raise ValueError("Model produced invalid rating predictions.")
    clipped_fraction = float(np.mean((raw < 0.5) | (raw > 5.0)))
    return np.clip(raw, 0.5, 5.0), clipped_fraction


def fit_and_evaluate(
    estimator: Any,
    train: tuple[np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray],
    threads: int,
) -> dict[str, Any]:
    """Fit training-only preprocessing and model, then evaluate validation."""
    x_train, y_train = train
    x_val, y_val = validation
    with threadpool_limits(limits=threads):
        fit_started = perf_counter()
        estimator.fit(x_train, y_train)
        fit_seconds = perf_counter() - fit_started
        prediction_started = perf_counter()
        predictions, clipped_fraction = bounded_predictions(estimator, x_val)
        predict_seconds = perf_counter() - prediction_started
    return {
        **regression_metrics(y_val, predictions),
        "fit_seconds": round(fit_seconds, 4),
        "prediction_seconds": round(predict_seconds, 4),
        "clipped_prediction_fraction": clipped_fraction,
    }


def train_regression(
    model_config: dict[str, Any],
    regression_config: dict[str, Any],
    percentage: int,
    run_name: str,
    names: tuple[str, ...] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Train fixed configurations and publish only fully evaluated artifacts."""
    started = perf_counter()
    seed = model_config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_name):
        raise ValueError("Invalid regression run name.")
    if names is None:
        names = tuple(regression_config["models"])
    if (
        not names
        or len(set(names)) != len(names)
        or not set(names) <= set(MODEL_NAMES)
        or not set(names) <= set(regression_config["models"])
    ):
        raise ValueError(
            "Select distinct models defined in the regression configuration."
        )
    artifact_root = resolve_path(regression_config["artifacts"]["directory"])
    artifact_root.mkdir(parents=True, exist_ok=True)
    destination = artifact_root / run_name
    if destination.exists():
        raise FileExistsError(f"Experiment already exists: {destination}")

    arrays, metadata = load_supervised_samples(
        model_config,
        percentage,
        "regression",
        regression_config["resources"]["matrix_budget_mib"],
    )
    baseline_path = (
        resolve_path(model_config["reports"]["directory"])
        / f"baselines_{percentage:03d}pct.json"
    )
    baseline_report = verify_baseline_report(baseline_path, metadata)
    baseline_name, baseline_metrics = min(
        baseline_report["regression"].items(), key=lambda item: item[1]["rmse"]
    )
    baseline_rmse = baseline_metrics["rmse"]
    if not np.isfinite(baseline_rmse) or baseline_rmse <= 0:
        raise ValueError("Baseline RMSE must be positive and finite.")
    threads = model_config["resources"]["threads"]

    results = {}
    with TemporaryDirectory(prefix=".regression_", dir=artifact_root) as staging:
        pending = Path(staging) / "output"
        pending.mkdir()
        for name in names:
            print(f"Training {name} on {metadata['train_rows']:,} rows...", flush=True)
            parameters = regression_config["models"][name]
            estimator = make_regressor(name, parameters, seed, threads)
            library = estimator_library(name)
            metrics = fit_and_evaluate(
                estimator, arrays["train"], arrays["validation"], threads
            )
            artifact = pending / f"{name}.joblib"
            joblib.dump(
                {
                    "model_name": name,
                    "estimator": estimator,
                    "task": "regression",
                    "feature_columns": FEATURE_COLUMNS,
                    "prediction_bounds": (0.5, 5.0),
                    "scikit_learn_version": sklearn.__version__,
                    "matrix_dtype": "float32",
                    "estimator_library": library,
                },
                artifact,
                compress=3,
            )
            native_artifact = save_native_booster(name, estimator, pending)
            native_metadata = (
                {
                    "filename": native_artifact.name,
                    "sha256": hashlib.sha256(native_artifact.read_bytes()).hexdigest(),
                    "size_bytes": native_artifact.stat().st_size,
                }
                if native_artifact is not None
                else None
            )
            results[name] = {
                **metrics,
                "parameters": parameters,
                "estimator_library": library,
                "native_artifact": native_metadata,
                "rmse_improvement_pct": 100.0
                * (baseline_rmse - metrics["rmse"])
                / baseline_rmse,
                "artifact": f"{name}.joblib",
                "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                "artifact_bytes": artifact.stat().st_size,
            }
            del estimator

        best_name = min(results, key=lambda name: results[name]["rmse"])
        report = {
            "status": "passed",
            "run_name": run_name,
            "evaluation_partition": "validation",
            "test_evaluated": False,
            "feature_columns": list(FEATURE_COLUMNS),
            "predictor_count": len(FEATURE_COLUMNS),
            "experiment_config_version": regression_config["version"],
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            **metadata,
            "baseline": {
                "name": baseline_name,
                "metrics": baseline_metrics,
                "report_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
            },
            "models": results,
            "best_trainable_model": best_name,
            "threads": threads,
            "elapsed_seconds": round(perf_counter() - started, 4),
            "process_peak_memory_mib": round(peak_memory_mib(), 4),
        }
        write_report(report, pending / "manifest.json")
        if destination.exists():
            raise FileExistsError(f"Experiment already exists: {destination}")
        pending.rename(destination)

    return report, destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--regression-config", default="configs/regression.yaml")
    parser.add_argument("--sample-percentage", type=int)
    parser.add_argument("--run-name")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES)
    args = parser.parse_args()
    config = load_model_config(args.config)
    regression = load_regression_config(args.regression_config)
    percentage = (
        config["sampling"]["default_percentage"]
        if args.sample_percentage is None
        else args.sample_percentage
    )
    run_name = args.run_name or f"regression_{percentage:03d}pct"
    report, artifact_directory = train_regression(
        config,
        regression,
        percentage,
        run_name,
        tuple(args.models) if args.models else None,
    )
    output = resolve_path(config["reports"]["directory"]) / f"{run_name}.json"
    write_report(report, output)

    print(f"\nTraining rows: {report['train_rows']:,}")
    print(f"Validation rows: {report['validation_rows']:,}")
    print(f"Matrix size: {report['matrix_size_mib']:.2f} MiB")
    print(f"Statistical benchmark: {report['baseline']['name']}")
    print(f"Baseline RMSE: {report['baseline']['metrics']['rmse']:.5f}")
    print(
        f"{'Model':30s} {'RMSE':>10s} {'MAE':>10s} {'Improvement':>12s} {'Fit(s)':>10s}"
    )
    for name, metrics in report["models"].items():
        print(
            f"{name:30s} {metrics['rmse']:10.5f} {metrics['mae']:10.5f} "
            f"{metrics['rmse_improvement_pct']:11.2f}% {metrics['fit_seconds']:10.2f}"
        )
    print(
        json.dumps(
            {
                "status": report["status"],
                "best_trainable_model": report["best_trainable_model"],
                "elapsed_seconds": report["elapsed_seconds"],
                "process_peak_memory_mib": report["process_peak_memory_mib"],
                "artifact_directory": str(artifact_directory),
                "report": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
