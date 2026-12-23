"""Exploratory cold-user fallback and warm-user residual feature ablations."""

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
from threadpoolctl import threadpool_limits

from src.evaluation.baseline_metrics import regression_metrics
from src.evaluation.regression_diagnostics import cohort_metrics, paired_user_bootstrap
from src.features.resources import peak_memory_mib
from src.models.boosted_regressors import estimator_library
from src.models.dataset import (
    FEATURE_COLUMNS,
    FEATURE_GROUPS,
    load_feature_manifest,
    load_model_config,
    register_sample,
    register_source,
    validate_sampling,
)
from src.models.diagnose_regression import (
    baseline_context_sql,
    load_local_estimator,
    validate_experiment,
)
from src.models.prepare import write_report
from src.models.train_regression import (
    bounded_predictions,
    load_regression_config,
    make_regressor,
)
from src.models.training_data import load_supervised_samples, verify_baseline_report
from src.utils.config import resolve_path

FEATURE_SETS = {
    "history_only": ("historical",),
    "history_content": ("historical", "content"),
    "history_affinity": ("historical", "affinity"),
    "all_features": ("historical", "content", "affinity"),
}


def feature_subset(name: str) -> tuple[tuple[str, ...], np.ndarray]:
    """Return a stable subset of the original feature contract."""
    if name not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {name}")
    selected = {
        feature for group in FEATURE_SETS[name] for feature in FEATURE_GROUPS[group]
    }
    columns = tuple(feature for feature in FEATURE_COLUMNS if feature in selected)
    indices = np.array([FEATURE_COLUMNS.index(name) for name in columns], dtype=int)
    return columns, indices


def gated_predictions(baseline: Any, candidate: Any, user_cold: Any) -> np.ndarray:
    """Preserve the statistical prediction exactly for cold users."""
    base = np.asarray(baseline, dtype=np.float64)
    prediction = np.asarray(candidate, dtype=np.float64)
    cold = np.asarray(user_cold)
    if (
        base.ndim != 1
        or not base.size
        or not (base.shape == prediction.shape == cold.shape)
        or not np.isfinite(base).all()
        or not np.isfinite(prediction).all()
        or not np.isin(cold, (0, 1)).all()
        or np.any((base < 0.5) | (base > 5.0))
    ):
        raise ValueError("Invalid aligned baseline, candidate or cold-user flag.")
    return np.where(cold == 1, base, np.clip(prediction, 0.5, 5.0))


def fit_warm_residual(
    estimator: Any,
    train: tuple[np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray],
    train_context: dict[str, np.ndarray],
    validation_context: dict[str, np.ndarray],
    indices: np.ndarray,
    threads: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Learn residual ratings using warm training interactions only."""
    train_x, train_y = train
    val_x, _ = validation
    train_cold = np.asarray(train_context["user_is_cold"])
    val_cold = np.asarray(validation_context["user_is_cold"])
    train_base = np.asarray(train_context["baseline_prediction"], dtype=np.float64)
    val_base = np.asarray(validation_context["baseline_prediction"], dtype=np.float64)
    for matrix, cold, baseline in (
        (train_x, train_cold, train_base),
        (val_x, val_cold, val_base),
    ):
        if (
            cold.shape != (len(matrix),)
            or baseline.shape != cold.shape
            or not np.isin(cold, (0, 1)).all()
            or not np.isfinite(baseline).all()
            or np.any((baseline < 0.5) | (baseline > 5.0))
        ):
            raise ValueError("Residual context is invalid or misaligned.")
    warm_train = np.flatnonzero(train_cold == 0)
    warm_val = np.flatnonzero(val_cold == 0)
    if not warm_train.size or not warm_val.size:
        raise ValueError("Warm training and validation interactions are required.")

    # Fit residuals relative to each row's strictly historical bias prediction.
    x = train_x[np.ix_(warm_train, indices)]
    y = (train_y[warm_train] - train_base[warm_train]).astype(np.float32)
    with threadpool_limits(limits=threads):
        started = perf_counter()
        estimator.fit(x, y)
        fit_seconds = perf_counter() - started
        del x, y
        started = perf_counter()
        residual = np.asarray(
            estimator.predict(val_x[np.ix_(warm_val, indices)]), dtype=np.float64
        )
        if residual.shape != warm_val.shape or not np.isfinite(residual).all():
            raise ValueError("Invalid warm-user residual predictions.")
        candidate = val_base.copy()
        candidate[warm_val] += residual
        predictions = gated_predictions(val_base, candidate, val_cold)
        predict_seconds = perf_counter() - started
    return predictions, {
        "warm_train_rows": int(warm_train.size),
        "warm_validation_rows": int(warm_val.size),
        "fit_seconds": round(fit_seconds, 4),
        "prediction_seconds": round(predict_seconds, 4),
    }


def evaluate_policy(
    y: np.ndarray,
    base: np.ndarray,
    predictions: np.ndarray,
    context: dict[str, np.ndarray],
    *,
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate a routed policy overall and by warm/cold-user cohorts."""
    cold = np.asarray(context["user_is_cold"]) == 1
    if not np.array_equal(predictions[cold], base[cold]):
        raise ValueError("Cold-user predictions must match the baseline exactly.")
    baseline_metrics = regression_metrics(y, base)
    metrics = regression_metrics(y, predictions)
    return {
        "metrics": metrics,
        "rmse_improvement_pct": 100
        * (baseline_metrics["rmse"] - metrics["rmse"])
        / baseline_metrics["rmse"],
        "paired_user_bootstrap": paired_user_bootstrap(
            y,
            base,
            predictions,
            context["userId"],
            repetitions=repetitions,
            seed=seed,
        ),
        "cold_start_cohorts": cohort_metrics(
            y,
            base,
            predictions,
            context["userId"],
            context["user_is_cold"],
            context["movie_is_cold"],
        ),
        "warm_user_metrics": regression_metrics(y[~cold], predictions[~cold]),
        "cold_user_baseline_preserved": True,
    }


def load_contexts(
    config: dict[str, Any],
    percentage: int,
    arrays: dict[str, tuple[np.ndarray, np.ndarray]],
    smoothing: float,
) -> dict[str, dict[str, np.ndarray]]:
    """Load full-precision baseline predictions aligned to the supervised arrays."""
    root = resolve_path(config["dataset"]["run_directory"])
    manifest = load_feature_manifest(root, config["dataset"]["expected_rows"])
    contexts = {}
    with duckdb.connect(
        config={
            "threads": config["resources"]["threads"],
            "memory_limit": config["resources"]["memory_limit"],
        }
    ) as connection:
        for split in ("train", "validation"):
            register_source(connection, root, manifest, split)
            view = register_sample(
                connection, split, percentage, config["sampling"]["seed"]
            )
            context = connection.execute(
                baseline_context_sql(view, smoothing)
            ).fetchnumpy()
            if not np.array_equal(arrays[split][1], context["rating"]):
                raise ValueError(
                    f"{split}: statistical context and labels do not align."
                )
            contexts[split] = context
    return contexts


def experiment(
    config: dict[str, Any],
    regression_config: dict[str, Any],
    percentage: int,
    run_name: str,
    direct_runs: tuple[str, ...],
    feature_sets: tuple[str, ...],
    repetitions: int,
) -> tuple[dict[str, Any], Path]:
    """Compare frozen-history routing and residual correction ablations."""
    started = perf_counter()
    seed = config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_name):
        raise ValueError("Invalid residual experiment name.")
    if not feature_sets or len(set(feature_sets)) != len(feature_sets):
        raise ValueError("Select distinct residual feature sets.")
    for name in feature_sets:
        feature_subset(name)

    artifact_root = resolve_path(regression_config["artifacts"]["directory"])
    artifact_root.mkdir(parents=True, exist_ok=True)
    destination = artifact_root / run_name
    if destination.exists():
        raise FileExistsError(f"Experiment already exists: {destination}")

    arrays, metadata = load_supervised_samples(
        config,
        percentage,
        "regression",
        regression_config["resources"]["matrix_budget_mib"],
    )
    baseline_path = (
        resolve_path(config["reports"]["directory"])
        / f"baselines_{percentage:03d}pct.json"
    )
    baseline_report = verify_baseline_report(baseline_path, metadata)
    baseline_hash = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    smoothing = baseline_report["smoothing_strength"]
    original = baseline_report["regression"]["user_movie_bias"]
    contexts = load_contexts(config, percentage, arrays, smoothing)
    ctx = contexts["validation"]
    x_val, y_val = arrays["validation"]
    base = np.asarray(ctx["baseline_prediction"], dtype=np.float64)
    baseline_metrics = regression_metrics(y_val, base)
    if not np.isclose(baseline_metrics["rmse"], original["rmse"], rtol=1e-8, atol=1e-9):
        raise ValueError(
            "Bias baseline does not reproduce the original validation result."
        )

    threads = config["resources"]["threads"]
    direct_results = {}
    for run in direct_runs:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run):
            raise ValueError("Invalid direct experiment run name.")
        directory = artifact_root / run
        report = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        validate_experiment(report, metadata, baseline_hash)
        if report.get("scikit_learn_version") != sklearn.__version__:
            raise ValueError("Direct model scikit-learn version differs from runtime.")
        for name, model_report in report["models"].items():
            if name not in ("lightgbm", "xgboost"):
                continue
            if name in direct_results:
                raise ValueError(f"Duplicate direct estimator: {name}")
            estimator = load_local_estimator(directory, name, model_report)
            with threadpool_limits(limits=threads):
                direct, _ = bounded_predictions(estimator, x_val)
            reproduced = regression_metrics(y_val, direct)
            if not np.isclose(reproduced["rmse"], model_report["rmse"], rtol=1e-6):
                raise ValueError(
                    f"{name}: saved direct model RMSE could not be reproduced."
                )
            predictions = gated_predictions(base, direct, ctx["user_is_cold"])
            direct_results[name] = {
                "source_experiment": run,
                **evaluate_policy(
                    y_val,
                    base,
                    predictions,
                    ctx,
                    repetitions=repetitions,
                    seed=seed,
                ),
            }
            del estimator, direct, predictions

    parameters = regression_config["models"]["lightgbm"]
    residual_results = {}
    with TemporaryDirectory(prefix=".residual_", dir=artifact_root) as staging:
        pending = Path(staging) / "output"
        pending.mkdir()
        for name in feature_sets:
            columns, indices = feature_subset(name)
            print(f"Training residual_{name} ({len(columns)} features)...", flush=True)
            estimator = make_regressor("lightgbm", parameters, seed, threads)
            predictions, timing = fit_warm_residual(
                estimator,
                arrays["train"],
                arrays["validation"],
                contexts["train"],
                ctx,
                indices,
                threads,
            )
            result = evaluate_policy(
                y_val,
                base,
                predictions,
                ctx,
                repetitions=repetitions,
                seed=seed,
            )
            library = estimator_library("lightgbm")
            artifact = pending / f"residual_{name}.joblib"
            native = pending / f"residual_{name}.txt"
            joblib.dump(
                {
                    "model_name": f"residual_{name}",
                    "estimator": estimator,
                    "task": "residual_regression",
                    "feature_columns": columns,
                    "full_feature_columns": FEATURE_COLUMNS,
                    "statistical_baseline": "user_movie_bias",
                    "baseline_smoothing": smoothing,
                    "user_cold_policy": "use_baseline",
                    "prediction_bounds": (0.5, 5.0),
                    "estimator_library": library,
                    "scikit_learn_version": sklearn.__version__,
                },
                artifact,
                compress=3,
            )
            estimator.booster_.save_model(str(native))
            residual_results[name] = {
                **timing,
                **result,
                "feature_columns": list(columns),
                "feature_count": len(columns),
                "artifact": artifact.name,
                "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                "native_artifact": native.name,
                "native_artifact_sha256": hashlib.sha256(
                    native.read_bytes()
                ).hexdigest(),
            }
            del estimator, predictions

        all_models = {
            **{
                f"direct_gated_{name}": result
                for name, result in direct_results.items()
            },
            **{f"residual_{name}": result for name, result in residual_results.items()},
        }
        best = min(all_models, key=lambda name: all_models[name]["metrics"]["rmse"])
        report = {
            "status": "passed",
            "run_name": run_name,
            "evaluation_partition": "validation",
            "test_evaluated": False,
            "exploratory_policy_selected_after_validation_diagnostics": True,
            "statistical_baseline": "user_movie_bias",
            "baseline_metrics": baseline_metrics,
            "baseline_report_sha256": baseline_hash,
            "baseline_smoothing": smoothing,
            "policy": "cold users use bias baseline; warm users use a direct or residual model",
            "ablation_scope": "feature groups available to the residual model only",
            "lightgbm_parameters": parameters,
            "lightgbm_library": estimator_library("lightgbm"),
            **metadata,
            "warm_train_rows": int(
                np.count_nonzero(contexts["train"]["user_is_cold"] == 0)
            ),
            "warm_validation_rows": int(np.count_nonzero(ctx["user_is_cold"] == 0)),
            "models": all_models,
            "best_validation_policy": best,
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
    parser.add_argument(
        "--regression-config", default="configs/regression_boosting.yaml"
    )
    parser.add_argument("--sample-percentage", type=int, default=10)
    parser.add_argument("--run-name")
    parser.add_argument("--direct-runs", nargs="+", required=True)
    parser.add_argument("--feature-sets", nargs="+", choices=tuple(FEATURE_SETS))
    parser.add_argument("--repetitions", type=int, default=2000)
    args = parser.parse_args()
    config = load_model_config(args.config)
    regression = load_regression_config(args.regression_config)
    run_name = args.run_name or f"residual_regression_{args.sample_percentage:03d}pct"
    report, directory = experiment(
        config,
        regression,
        args.sample_percentage,
        run_name,
        tuple(args.direct_runs),
        tuple(args.feature_sets or FEATURE_SETS),
        args.repetitions,
    )
    output = resolve_path(config["reports"]["directory"]) / f"{run_name}.json"
    write_report(report, output)
    print(f"\nWarm training interactions: {report['warm_train_rows']:,}")
    print(f"Warm validation interactions: {report['warm_validation_rows']:,}")
    print(f"Baseline RMSE: {report['baseline_metrics']['rmse']:.5f}")
    print(f"{'Policy':34s} {'RMSE':>10s} {'MAE':>10s} {'Delta RMSE 95% CI':>25s}")
    for name, item in report["models"].items():
        metrics = item["metrics"]
        ci = item["paired_user_bootstrap"]["rmse"]
        interval = f"[{ci['ci95_lower']:.5f}, {ci['ci95_upper']:.5f}]"
        print(
            f"{name:34s} {metrics['rmse']:10.5f} {metrics['mae']:10.5f} {interval:>25s}"
        )
    print(
        json.dumps(
            {
                "status": report["status"],
                "best_validation_policy": report["best_validation_policy"],
                "elapsed_seconds": report["elapsed_seconds"],
                "process_peak_memory_mib": report["process_peak_memory_mib"],
                "artifact_directory": str(directory),
                "report": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
