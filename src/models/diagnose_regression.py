"""Re-evaluate locally trained regression artifacts on audited validation data."""

import argparse
import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import duckdb
import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from src.evaluation.baseline_metrics import regression_metrics
from src.evaluation.regression_diagnostics import cohort_metrics, paired_user_bootstrap
from src.models.baselines import matching_audit, validate_settings
from src.models.dataset import (
    FEATURE_COLUMNS,
    FEATURE_GROUPS,
    load_feature_manifest,
    load_model_config,
    quote_identifier,
    register_sample,
    register_source,
    validate_sampling,
)
from src.models.prepare import write_report
from src.models.train_regression import bounded_predictions
from src.models.training_data import load_matrix, verify_baseline_report
from src.utils.config import resolve_path


def baseline_context_sql(view: str, smoothing: float) -> str:
    """Produce the original bias baseline and aligned cohort metadata."""
    validate_settings(smoothing, 0.5)
    alpha = float(smoothing)
    source = quote_identifier(view)
    return f"""
        WITH priors AS (
            SELECT userId, movieId, timestamp, rating,
                user_is_cold, movie_is_cold,
                global_mean_rating AS global_mean,
                (user_rating_count * user_mean_rating + {alpha} * global_mean_rating)
                    / (user_rating_count + {alpha}) AS user_mean,
                (movie_rating_count * movie_mean_rating + {alpha} * global_mean_rating)
                    / (movie_rating_count + {alpha}) AS movie_mean
            FROM {source}
        )
        SELECT userId, rating, user_is_cold, movie_is_cold,
            GREATEST(0.5, LEAST(5.0, user_mean + movie_mean - global_mean))
                AS baseline_prediction
        FROM priors
        ORDER BY userId, movieId, timestamp
    """


def validate_experiment(
    report: dict[str, Any], metadata: dict[str, Any], baseline_hash: str
) -> None:
    """Verify the exact validation population and predictor order."""
    keys = (
        "sample_percentage",
        "seed",
        "validation_rows",
        "feature_manifest_sha256",
        "dataset_audit_sha256",
    )
    if (
        report.get("status") != "passed"
        or report.get("evaluation_partition") != "validation"
        or report.get("test_evaluated") is not False
        or tuple(report.get("feature_columns", ())) != FEATURE_COLUMNS
        or any(report.get(key) != metadata[key] for key in keys)
        or report.get("baseline", {}).get("report_sha256") != baseline_hash
    ):
        raise ValueError("Experiment does not match the audited validation benchmark.")


def load_local_estimator(
    directory: Path,
    name: str,
    model_report: dict[str, Any],
) -> Any:
    """Load a trusted local joblib artifact after checking its recorded digest."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("Invalid estimator name.")
    filename = f"{name}.joblib"
    if model_report.get("artifact") != filename:
        raise ValueError("Model artifact filename differs from the experiment.")
    artifact = directory / filename
    if (
        hashlib.sha256(artifact.read_bytes()).hexdigest()
        != model_report["artifact_sha256"]
    ):
        raise ValueError("Model artifact checksum differs from the experiment.")
    library = model_report.get("estimator_library")
    if library and version(library["package"]) != library["version"]:
        raise ValueError("Estimator package version differs from its training version.")
    # Joblib uses pickle: only use outputs from your own trusted local training runs.
    bundle = joblib.load(artifact)
    if (
        bundle.get("model_name") != name
        or bundle.get("task") != "regression"
        or tuple(bundle.get("feature_columns", ())) != FEATURE_COLUMNS
        or tuple(bundle.get("prediction_bounds", ())) != (0.5, 5.0)
        or bundle.get("scikit_learn_version") != sklearn.__version__
    ):
        raise ValueError("Model artifact metadata does not match the current contract.")
    return bundle["estimator"]


def gain_importance(name: str, estimator: Any) -> dict[str, Any] | None:
    """Report within-model normalized total split gain for external boosters."""
    if name == "lightgbm":
        gains = np.asarray(
            estimator.booster_.feature_importance(importance_type="gain"),
            dtype=np.float64,
        )
    elif name == "xgboost":
        scores = estimator.get_booster().get_score(importance_type="total_gain")
        gains = np.array(
            [scores.get(f"f{i}", 0.0) for i in range(len(FEATURE_COLUMNS))]
        )
    else:
        return None
    if gains.shape != (len(FEATURE_COLUMNS),) or not np.isfinite(gains).all():
        raise ValueError("Feature importance does not match the feature contract.")
    total = gains.sum()
    if total <= 0:
        raise ValueError("No positive split gain was reported by the model.")
    normalized = gains / total
    by_feature = dict(zip(FEATURE_COLUMNS, normalized.tolist(), strict=True))
    return {
        "method": "normalized total training split gain; not causal importance",
        "feature_groups": {
            group: sum(by_feature[name] for name in columns)
            for group, columns in FEATURE_GROUPS.items()
        },
        "features": dict(sorted(by_feature.items(), key=lambda item: -item[1])),
    }


def diagnose(
    config: dict[str, Any],
    percentage: int,
    runs: tuple[str, ...],
    repetitions: int,
    artifact_root: Path,
) -> dict[str, Any]:
    """Compare saved models on the original validation sample only."""
    started = perf_counter()
    seed = config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    root = resolve_path(config["dataset"]["run_directory"])
    manifest = load_feature_manifest(root, config["dataset"]["expected_rows"])
    manifest_hash = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    report_root = resolve_path(config["reports"]["directory"])
    audit_path, audit = matching_audit(report_root, percentage, seed, manifest_hash)
    metadata = {
        "sample_percentage": percentage,
        "seed": seed,
        "validation_rows": audit["partitions"]["validation"]["sample_rows"],
        "feature_manifest_sha256": manifest_hash,
        "dataset_audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
    }
    baseline_path = report_root / f"baselines_{percentage:03d}pct.json"
    baseline_hash = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    baseline_report = verify_baseline_report(baseline_path, metadata)
    benchmark_name = min(
        baseline_report["regression"],
        key=lambda name: baseline_report["regression"][name]["rmse"],
    )
    if benchmark_name != "user_movie_bias":
        raise ValueError(
            "Diagnostic implementation expects the user-movie bias benchmark."
        )

    with duckdb.connect(
        config={
            "threads": config["resources"]["threads"],
            "memory_limit": config["resources"]["memory_limit"],
        }
    ) as connection:
        register_source(connection, root, manifest, "validation")
        view = register_sample(connection, "validation", percentage, seed)
        matrix, ratings = load_matrix(
            connection, view, "regression", metadata["validation_rows"]
        )
        context = connection.execute(
            baseline_context_sql(view, baseline_report["smoothing_strength"])
        ).fetchnumpy()

    if not np.array_equal(ratings, context["rating"]):
        raise ValueError("Validation context is not aligned with model labels.")
    baseline = np.asarray(context["baseline_prediction"], dtype=np.float64)
    baseline_metrics = regression_metrics(ratings, baseline)
    original = baseline_report["regression"][benchmark_name]
    if any(
        not np.isclose(baseline_metrics[key], original[key], rtol=1e-8, atol=1e-9)
        for key in ("rmse", "mae")
    ):
        raise ValueError("Recomputed bias baseline differs from the saved benchmark.")

    summaries = {}
    for run in runs:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run):
            raise ValueError("Invalid experiment run name.")
        directory = artifact_root / run
        report = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        validate_experiment(report, metadata, baseline_hash)
        if report.get("scikit_learn_version") != sklearn.__version__:
            raise ValueError(
                "Experiment scikit-learn version differs from this runtime."
            )
        for name, model_report in report["models"].items():
            if name in summaries:
                raise ValueError(f"Duplicate model name across runs: {name}")
            print(f"Diagnosing {name}...", flush=True)
            estimator = load_local_estimator(directory, name, model_report)
            with threadpool_limits(limits=config["resources"]["threads"]):
                predictions, _ = bounded_predictions(estimator, matrix)
                importance = gain_importance(name, estimator)
            metrics = regression_metrics(ratings, predictions)
            if any(
                not np.isclose(metrics[key], model_report[key], rtol=1e-6, atol=1e-8)
                for key in ("rmse", "mae")
            ):
                raise ValueError(
                    f"{name}: saved validation metrics could not be reproduced."
                )
            summaries[name] = {
                "run": run,
                "metrics": metrics,
                "paired_user_bootstrap": paired_user_bootstrap(
                    ratings,
                    baseline,
                    predictions,
                    context["userId"],
                    repetitions=repetitions,
                    seed=seed,
                ),
                "cold_start_cohorts": cohort_metrics(
                    ratings,
                    baseline,
                    predictions,
                    context["userId"],
                    context["user_is_cold"],
                    context["movie_is_cold"],
                ),
                "gain_importance": importance,
            }
            del estimator

    return {
        "status": "passed",
        "evaluation_partition": "validation",
        "test_evaluated": False,
        **metadata,
        "benchmark_name": benchmark_name,
        "benchmark_metrics": baseline_metrics,
        "bootstrap_interpretation": (
            "Exploratory paired 95% user-cluster intervals, conditional on trained "
            "models and observed validation sample; negative delta favors model."
        ),
        "models": summaries,
        "elapsed_seconds": round(perf_counter() - started, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--sample-percentage", type=int, default=10)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--repetitions", type=int, default=2000)
    parser.add_argument("--artifact-directory", default="models/experiments")
    args = parser.parse_args()
    config = load_model_config(args.config)
    report = diagnose(
        config,
        args.sample_percentage,
        tuple(args.runs),
        args.repetitions,
        resolve_path(args.artifact_directory),
    )
    output = resolve_path(config["reports"]["directory"]) / (
        f"regression_diagnostics_{args.sample_percentage:03d}pct.json"
    )
    write_report(report, output)
    print("\nPAIRED USER-CLUSTER BOOTSTRAP (model minus bias baseline)")
    print(f"{'Model':30s} {'RMSE delta':>11s} {'95% CI':>23s} {'MAE delta':>11s}")
    for name, model in report["models"].items():
        pairs = model["paired_user_bootstrap"]
        rmse, mae = pairs["rmse"], pairs["mae"]
        interval = f"[{rmse['ci95_lower']:.5f}, {rmse['ci95_upper']:.5f}]"
        print(f"{name:30s} {rmse['delta']:11.5f} {interval:>23s} {mae['delta']:11.5f}")

    for name, model in report["models"].items():
        print(f"\n{name.upper()}: COHORT RESULTS")
        print(f"{'Cohort':30s} {'Rows':>10s} {'Base RMSE':>12s} {'Model RMSE':>12s}")
        for cohort, values in model["cold_start_cohorts"].items():
            if values["rows"]:
                print(
                    f"{cohort:30s} {values['rows']:10,d} "
                    f"{values['baseline']['rmse']:12.5f} "
                    f"{values['model']['rmse']:12.5f}"
                )
        importance = model["gain_importance"]
        if importance:
            print("Feature-group share of total split gain:")
            for group, share in importance["feature_groups"].items():
                print(f"  {group}: {100 * share:.2f}%")
    print(f"\nRuntime: {report['elapsed_seconds']:.4f} s")
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
