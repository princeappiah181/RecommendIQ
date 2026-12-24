"""Train preference classifiers and evaluate on the audited validation sample."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import duckdb
import joblib
import numpy as np
import sklearn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.evaluation.classification_diagnostics import probability_diagnostics
from src.features.resources import peak_memory_mib
from src.models.baselines import CLASSIFICATION_MODELS, validate_settings
from src.models.boosted_regressors import estimator_library, save_native_booster
from src.models.dataset import (
    FEATURE_COLUMNS,
    load_feature_manifest,
    load_model_config,
    quote_identifier,
    register_sample,
    register_source,
    validate_sampling,
)
from src.models.prepare import write_report
from src.models.training_data import load_supervised_samples, verify_baseline_report
from src.utils.config import resolve_path

MODEL_NAMES = ("logistic_regression", "lightgbm", "xgboost")


def load_classification_config(
    path: str | Path = "configs/classification.yaml",
) -> dict[str, Any]:
    """Load fixed classification settings without modifying the dataset contract."""
    with resolve_path(path).open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    if not isinstance(document, dict) or not isinstance(
        document.get("classification"), dict
    ):
        raise TypeError("Missing classification configuration mapping.")
    config = document["classification"]
    if config.get("version") != "1.0.0":
        raise ValueError("Unsupported classification configuration version.")
    models = config["models"]
    if not isinstance(models, dict):
        raise TypeError("Classification models must be a mapping.")
    if not models or not set(models) <= set(MODEL_NAMES):
        raise ValueError("Classification configuration contains unsupported models.")
    validate_settings(10.0, config["threshold"])
    bins = config["calibration_bins"]
    if not isinstance(bins, int) or isinstance(bins, bool) or not 2 <= bins <= 100:
        raise ValueError("Calibration bin count must be an integer from 2 to 100.")
    return config


def make_classifier(
    name: str, parameters: dict[str, Any], seed: int, threads: int = 2
) -> Any:
    """Create a fresh CPU estimator with training-only preprocessing."""
    if threads < 1:
        raise ValueError("Thread count must be positive.")
    if name == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=parameters["C"],
                        solver="lbfgs",
                        max_iter=parameters["max_iter"],
                        tol=parameters["tolerance"],
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            objective="binary",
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
        from xgboost import XGBClassifier

        return XGBClassifier(
            objective="binary:logistic",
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
            eval_metric="logloss",
            random_state=seed,
            n_jobs=threads,
            verbosity=0,
        )
    raise ValueError(f"Unknown classification model: {name}")


def positive_probabilities(estimator: Any, matrix: np.ndarray) -> np.ndarray:
    """Resolve the positive class using classes_, rather than assuming its index."""
    classes = np.asarray(estimator.classes_)
    if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
        raise ValueError("Fitted classifier must expose both binary classes.")
    raw = np.asarray(estimator.predict_proba(matrix), dtype=np.float64)
    if (
        raw.shape != (len(matrix), 2)
        or not np.isfinite(raw).all()
        or np.any((raw < 0.0) | (raw > 1.0))
        or not np.allclose(raw.sum(axis=1), 1.0, rtol=0.0, atol=1e-6)
    ):
        raise ValueError("Classifier produced invalid probabilities.")
    return raw[:, int(np.flatnonzero(classes == 1)[0])]


def classification_context_sql(view: str, smoothing: float) -> str:
    """Reproduce full-precision statistical baselines in supervised matrix order."""
    validate_settings(smoothing, 0.5)
    alpha = float(smoothing)
    return f"""
        WITH priors AS (
            SELECT userId, movieId, timestamp, liked,
                user_is_cold, movie_is_cold, affinity_seen_genre_count,
                global_positive_ratio AS global_rate,
                (user_rating_count * user_positive_ratio
                    + {alpha} * global_positive_ratio)
                    / (user_rating_count + {alpha}) AS user_rate,
                (movie_rating_count * movie_positive_ratio
                    + {alpha} * global_positive_ratio)
                    / (movie_rating_count + {alpha}) AS movie_rate,
                affinity_positive_ratio
            FROM {quote_identifier(view)}
        )
        SELECT liked, user_is_cold, movie_is_cold,
            global_rate AS clf_global_rate,
            user_rate AS clf_user_rate_shrunk,
            movie_rate AS clf_movie_rate_shrunk,
            (user_rate + movie_rate) / 2.0 AS clf_user_movie_average,
            CASE WHEN affinity_seen_genre_count > 0 THEN affinity_positive_ratio
                ELSE user_rate END AS clf_genre_affinity
        FROM priors
        ORDER BY userId, movieId, timestamp
    """


def load_validation_context(
    config: dict[str, Any], percentage: int, smoothing: float, metadata: dict[str, Any]
) -> dict[str, np.ndarray]:
    """Fetch only narrow validation context, never test interactions."""
    root = resolve_path(config["dataset"]["run_directory"])
    manifest = load_feature_manifest(root, config["dataset"]["expected_rows"])
    digest = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    if digest != metadata["feature_manifest_sha256"]:
        raise ValueError("Feature manifest changed while loading validation context.")
    with duckdb.connect(
        config={
            "threads": config["resources"]["threads"],
            "memory_limit": config["resources"]["memory_limit"],
        }
    ) as connection:
        register_source(connection, root, manifest, "validation")
        view = register_sample(connection, "validation", percentage, metadata["seed"])
        context = connection.execute(
            classification_context_sql(view, smoothing)
        ).fetchnumpy()
    for key, values in context.items():
        if np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)):
            raise ValueError(f"Missing values in validation context: {key}.")
        if np.asarray(values).shape != (metadata["validation_rows"],):
            raise ValueError(f"Invalid validation context shape: {key}.")
    return context


def verify_context(
    context: dict[str, np.ndarray], matrix: np.ndarray, labels: np.ndarray
) -> None:
    """Check label and cold-start flag alignment with the ordered feature arrays."""
    if not np.array_equal(context["liked"], labels):
        raise ValueError("Validation context labels do not match the matrix.")
    for name in ("user_is_cold", "movie_is_cold"):
        if not np.array_equal(context[name], matrix[:, FEATURE_COLUMNS.index(name)]):
            raise ValueError(f"Validation context does not match matrix flag: {name}.")


def evaluate_probabilities(
    labels: np.ndarray,
    probabilities: np.ndarray,
    context: dict[str, np.ndarray],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Use the same threshold, bins and cohort definitions for every predictor."""
    return probability_diagnostics(
        labels,
        probabilities,
        context["user_is_cold"],
        context["movie_is_cold"],
        threshold=config["threshold"],
        n_bins=config["calibration_bins"],
    )


def verify_classification_baselines(
    baseline_report: dict[str, Any],
    labels: np.ndarray,
    context: dict[str, np.ndarray],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Require the previous baseline threshold and reproduce its metric values."""
    if baseline_report["classification_threshold"] != config["threshold"]:
        raise ValueError("Classification threshold differs from the baseline report.")
    results = {}
    for name in CLASSIFICATION_MODELS:
        calculated = evaluate_probabilities(
            labels, context[f"clf_{name}"], context, config
        )
        recorded = baseline_report["classification"][name]
        for key, expected in recorded.items():
            actual = calculated[key]
            if expected is None:
                if actual is not None:
                    raise ValueError(f"Baseline metric differs: {name}/{key}.")
            elif actual is None or not np.isclose(
                actual, expected, rtol=1e-8, atol=1e-10
            ):
                raise ValueError(f"Baseline metric differs: {name}/{key}.")
        results[name] = calculated
    return results


def fit_and_evaluate(
    estimator: Any,
    train: tuple[np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray],
    context: dict[str, np.ndarray],
    classification_config: dict[str, Any],
    threads: int,
) -> dict[str, Any]:
    """Fit on training only, without validation early stopping or calibration."""
    x_train, y_train = train
    x_val, y_val = validation
    if set(np.unique(y_train).tolist()) != {0, 1}:
        raise ValueError("Training sample must contain both binary classes.")
    with threadpool_limits(limits=threads):
        started = perf_counter()
        estimator.fit(x_train, y_train.astype(np.int32))
        fit_seconds = perf_counter() - started
        started = perf_counter()
        predictions = positive_probabilities(estimator, x_val)
        predict_seconds = perf_counter() - started
    convergence = None
    if isinstance(estimator, Pipeline):
        classifier = estimator.named_steps["classifier"]
        convergence = {
            "iterations": int(np.max(classifier.n_iter_)),
            "iteration_limit_reached": bool(
                np.max(classifier.n_iter_) >= classifier.max_iter
            ),
        }
    return {
        **evaluate_probabilities(y_val, predictions, context, classification_config),
        "fit_seconds": round(fit_seconds, 4),
        "prediction_seconds": round(predict_seconds, 4),
        "convergence": convergence,
    }


def train_classification(
    model_config: dict[str, Any],
    classification_config: dict[str, Any],
    percentage: int,
    run_name: str,
    names: tuple[str, ...] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Publish a complete validation-only classification experiment."""
    started = perf_counter()
    seed = model_config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_name):
        raise ValueError("Invalid classification run name.")
    if names is None:
        names = tuple(classification_config["models"])
    if (
        not names
        or len(set(names)) != len(names)
        or not set(names) <= set(MODEL_NAMES)
        or not set(names) <= set(classification_config["models"])
    ):
        raise ValueError("Select distinct models in the classification configuration.")

    artifact_root = resolve_path(classification_config["artifacts"]["directory"])
    artifact_root.mkdir(parents=True, exist_ok=True)
    destination = artifact_root / run_name
    report_path = (
        resolve_path(model_config["reports"]["directory"]) / f"{run_name}.json"
    )
    if destination.exists() or report_path.exists():
        raise FileExistsError(f"Experiment already exists: {run_name}")

    arrays, metadata = load_supervised_samples(
        model_config,
        percentage,
        "classification",
        classification_config["resources"]["matrix_budget_mib"],
    )
    baseline_path = (
        resolve_path(model_config["reports"]["directory"])
        / f"baselines_{percentage:03d}pct.json"
    )
    baseline_report = verify_baseline_report(baseline_path, metadata)
    baseline_hash = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    smoothing = baseline_report["smoothing_strength"]
    context = load_validation_context(model_config, percentage, smoothing, metadata)
    x_val, y_val = arrays["validation"]
    verify_context(context, x_val, y_val)
    if set(np.unique(y_val).tolist()) != {0, 1}:
        raise ValueError("Validation sample must contain both binary classes.")
    baselines = verify_classification_baselines(
        baseline_report, y_val, context, classification_config
    )
    best_auc_baseline = max(baselines, key=lambda name: baselines[name]["roc_auc"])
    best_loss_baseline = min(baselines, key=lambda name: baselines[name]["log_loss"])
    threads = model_config["resources"]["threads"]
    results = {}

    with TemporaryDirectory(prefix=".classification_", dir=artifact_root) as staging:
        pending = Path(staging) / "output"
        pending.mkdir()
        for name in names:
            print(f"Training {name} on {metadata['train_rows']:,} rows...", flush=True)
            parameters = classification_config["models"][name]
            estimator = make_classifier(name, parameters, seed, threads)
            library = estimator_library(name)
            metrics = fit_and_evaluate(
                estimator,
                arrays["train"],
                arrays["validation"],
                context,
                classification_config,
                threads,
            )
            artifact = pending / f"{name}.joblib"
            joblib.dump(
                {
                    "model_name": name,
                    "estimator": estimator,
                    "task": "classification",
                    "target": "liked",
                    "positive_class": 1,
                    "threshold": classification_config["threshold"],
                    "feature_columns": FEATURE_COLUMNS,
                    "matrix_dtype": "float32",
                    "estimator_library": library,
                    "scikit_learn_version": sklearn.__version__,
                },
                artifact,
                compress=3,
            )
            native = save_native_booster(name, estimator, pending)
            results[name] = {
                **metrics,
                "parameters": parameters,
                "estimator_library": library,
                "artifact": artifact.name,
                "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                "artifact_bytes": artifact.stat().st_size,
                "native_artifact": {
                    "filename": native.name,
                    "sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
                    "size_bytes": native.stat().st_size,
                }
                if native is not None
                else None,
                "auc_delta_vs_best_baseline": (
                    metrics["roc_auc"] - baselines[best_auc_baseline]["roc_auc"]
                ),
                "log_loss_delta_vs_best_baseline": (
                    metrics["log_loss"] - baselines[best_loss_baseline]["log_loss"]
                ),
            }
            del estimator
        best = max(results, key=lambda name: results[name]["roc_auc"])
        report = {
            "status": "passed",
            "run_name": run_name,
            "evaluation_partition": "validation",
            "test_evaluated": False,
            "selection_metric": "roc_auc",
            "experiment_config_version": classification_config["version"],
            "classification_threshold": classification_config["threshold"],
            "calibration_bins": classification_config["calibration_bins"],
            "calibration_scope": "diagnostics only; no fitted calibration",
            "feature_columns": list(FEATURE_COLUMNS),
            "predictor_count": len(FEATURE_COLUMNS),
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            **metadata,
            "baseline": {
                "report_sha256": baseline_hash,
                "smoothing_strength": smoothing,
                "best_roc_auc": best_auc_baseline,
                "best_log_loss": best_loss_baseline,
                "models": baselines,
            },
            "models": results,
            "best_trainable_model": best,
            "threads": threads,
            "elapsed_seconds": round(perf_counter() - started, 4),
            "process_peak_memory_mib": round(peak_memory_mib(), 4),
        }
        write_report(report, pending / "manifest.json")
        if destination.exists() or report_path.exists():
            raise FileExistsError(f"Experiment already exists: {run_name}")
        pending.rename(destination)
    return report, destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument(
        "--classification-config", default="configs/classification.yaml"
    )
    parser.add_argument("--sample-percentage", type=int)
    parser.add_argument("--run-name")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES)
    args = parser.parse_args()
    config = load_model_config(args.config)
    classification = load_classification_config(args.classification_config)
    percentage = (
        config["sampling"]["default_percentage"]
        if args.sample_percentage is None
        else args.sample_percentage
    )
    run_name = args.run_name or f"classification_{percentage:03d}pct"
    report, artifact_directory = train_classification(
        config,
        classification,
        percentage,
        run_name,
        tuple(args.models) if args.models else None,
    )
    output = resolve_path(config["reports"]["directory"]) / f"{run_name}.json"
    write_report(report, output)
    print(f"\nTraining rows: {report['train_rows']:,}")
    print(f"Validation rows: {report['validation_rows']:,}")
    print(f"Matrix size: {report['matrix_size_mib']:.2f} MiB")
    baselines = report["baseline"]["models"]
    best_auc = report["baseline"]["best_roc_auc"]
    best_loss = report["baseline"]["best_log_loss"]
    print(f"Best baseline ROC-AUC: {baselines[best_auc]['roc_auc']:.5f} ({best_auc})")
    print(
        f"Best baseline log loss: {baselines[best_loss]['log_loss']:.5f} ({best_loss})"
    )
    print(
        f"{'Model':22s} {'ROC-AUC':>9s} {'AP':>9s} {'F1':>9s} "
        f"{'Log loss':>9s} {'Brier':>9s} {'ECE':>9s} {'Fit(s)':>9s}"
    )
    for name, item in report["models"].items():
        print(
            f"{name:22s} {item['roc_auc']:9.5f} "
            f"{item['average_precision']:9.5f} {item['f1']:9.5f} "
            f"{item['log_loss']:9.5f} {item['brier_score']:9.5f} "
            f"{item['calibration']['expected_calibration_error']:9.5f} "
            f"{item['fit_seconds']:9.2f}"
        )
        if item["convergence"] and item["convergence"]["iteration_limit_reached"]:
            print(f"Warning: {name} reached its iteration limit.")
    selected = report["models"][report["best_trainable_model"]]
    print(f"\nCOHORT DIAGNOSTICS: {report['best_trainable_model']}")
    print(
        f"{'Cohort':29s} {'Rows':>10s} {'Base AUC':>10s} "
        f"{'Model AUC':>10s} {'Base loss':>10s} {'Model loss':>10s}"
    )

    def metric_text(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.5f}"

    for cohort, item in selected["cohorts"].items():
        base_auc = baselines[best_auc]["cohorts"][cohort]["metrics"] or {}
        base_loss = baselines[best_loss]["cohorts"][cohort]["metrics"] or {}
        metrics = item["metrics"] or {}
        print(
            f"{cohort:29s} {item['rows']:10,d} "
            f"{metric_text(base_auc.get('roc_auc')):>10s} "
            f"{metric_text(metrics.get('roc_auc')):>10s} "
            f"{metric_text(base_loss.get('log_loss')):>10s} "
            f"{metric_text(metrics.get('log_loss')):>10s}"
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
