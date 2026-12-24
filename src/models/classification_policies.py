"""Evaluate fixed cold-start preference policies using a trusted saved classifier."""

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

from src.evaluation.classification_diagnostics import probability_vectors
from src.features.resources import peak_memory_mib
from src.models.baselines import matching_audit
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
from src.models.train_classification import (
    classification_context_sql,
    evaluate_probabilities,
    load_classification_config,
    positive_probabilities,
    verify_classification_baselines,
    verify_context,
)
from src.models.training_data import load_matrix, verify_baseline_report
from src.utils.config import resolve_path

POLICY_NAMES = (
    "direct_xgboost",
    "cold_user_movie_rate",
    "cold_user_movie_average",
    "both_cold_global_rate",
    "cold_user_warm_movie_rate",
)


def policy_predictions(
    direct: np.ndarray, context: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Apply deterministic routing to original, uncalibrated probabilities."""
    p = np.asarray(direct, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError("Direct probabilities must be a vector.")
    _, p = probability_vectors(np.zeros(p.size), p)
    user_cold = np.asarray(context["user_is_cold"])
    movie_cold = np.asarray(context["movie_is_cold"])
    if (
        user_cold.shape != p.shape
        or movie_cold.shape != p.shape
        or not np.isin(user_cold, (0, 1)).all()
        or not np.isin(movie_cold, (0, 1)).all()
    ):
        raise ValueError("Cold-start flags must be aligned binary vectors.")
    baselines = {}
    for name in ("movie_rate_shrunk", "user_movie_average", "global_rate"):
        _, baselines[name] = probability_vectors(
            np.zeros(p.size), context[f"clf_{name}"]
        )
    cold = user_cold == 1
    both_cold = cold & (movie_cold == 1)
    cold_user_warm_movie = cold & (movie_cold == 0)
    return {
        "direct_xgboost": p.copy(),
        "cold_user_movie_rate": np.where(cold, baselines["movie_rate_shrunk"], p),
        "cold_user_movie_average": np.where(cold, baselines["user_movie_average"], p),
        "both_cold_global_rate": np.where(both_cold, baselines["global_rate"], p),
        "cold_user_warm_movie_rate": np.where(
            cold_user_warm_movie, baselines["movie_rate_shrunk"], p
        ),
    }


def paired_probability_bootstrap(
    actual: np.ndarray,
    reference: np.ndarray,
    predicted: np.ndarray,
    users: np.ndarray,
    *,
    repetitions: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """User-cluster percentile intervals for interaction-weighted loss deltas.

    Intervals describe conditional validation uncertainty, not uncertainty due
    to retraining, policy selection or dependence across users sharing movies.
    """
    y, b = probability_vectors(actual, reference)
    _, p = probability_vectors(actual, predicted)
    users = np.asarray(users)
    if users.shape != y.shape:
        raise ValueError("User IDs must align with probability vectors.")
    if not np.issubdtype(users.dtype, np.integer):
        raise TypeError("User identifiers must be integers.")
    if (
        not isinstance(repetitions, int)
        or isinstance(repetitions, bool)
        or repetitions < 100
    ):
        raise ValueError("At least 100 bootstrap repetitions are required.")
    if seed < 0:
        raise ValueError("Bootstrap seed must be nonnegative.")
    _, groups = np.unique(users, return_inverse=True)
    counts = np.bincount(groups)
    n_users = counts.size
    if n_users < 2:
        raise ValueError("At least two users are required for bootstrap intervals.")

    def log_losses(probability: np.ndarray) -> np.ndarray:
        safe = np.clip(probability, 1e-15, 1 - 1e-15)
        return -(y * np.log(safe) + (1 - y) * np.log1p(-safe))

    log_delta = log_losses(p) - log_losses(b)
    brier_delta = (p - y) ** 2 - (b - y) ** 2
    grouped_log = np.bincount(groups, weights=log_delta)
    grouped_brier = np.bincount(groups, weights=brier_delta)

    rng = np.random.default_rng(seed)
    samples_log = np.empty(repetitions)
    samples_brier = np.empty(repetitions)
    batch_size = min(128, max(1, 1_000_000 // n_users))
    for start in range(0, repetitions, batch_size):
        end = min(start + batch_size, repetitions)
        draws = rng.integers(0, n_users, size=(end - start, n_users))
        denominator = counts[draws].sum(axis=1)
        samples_log[start:end] = grouped_log[draws].sum(axis=1) / denominator
        samples_brier[start:end] = grouped_brier[draws].sum(axis=1) / denominator

    def summarize(delta: np.ndarray, samples: np.ndarray) -> dict[str, float]:
        low, high = np.quantile(samples, [0.025, 0.975])
        return {
            "delta": float(delta.mean()),
            "ci95_lower": float(low),
            "ci95_upper": float(high),
        }

    return {
        "comparison_direction": "policy_minus_reference",
        "users": int(n_users),
        "repetitions": repetitions,
        "seed": seed,
        "log_loss": summarize(log_delta, samples_log),
        "brier_score": summarize(brier_delta, samples_brier),
    }


def verify_source(
    source: dict[str, Any],
    metadata: dict[str, Any],
    classification: dict[str, Any],
    baseline_hash: str,
) -> None:
    """Check audited split, configuration, provenance and baseline identity."""
    keys = (
        "sample_percentage",
        "seed",
        "validation_rows",
        "feature_manifest_sha256",
        "dataset_audit_sha256",
    )
    if (
        source.get("status") != "passed"
        or source.get("task") != "classification"
        or source.get("evaluation_partition") != "validation"
        or source.get("test_evaluated") is not False
        or tuple(source.get("feature_columns", ())) != FEATURE_COLUMNS
        or any(source.get(key) != metadata[key] for key in keys)
        or source.get("baseline", {}).get("report_sha256") != baseline_hash
        or source.get("classification_threshold") != classification["threshold"]
        or source.get("calibration_bins") != classification["calibration_bins"]
        or source.get("scikit_learn_version") != sklearn.__version__
    ):
        raise ValueError(
            "Saved classification experiment does not match the benchmark."
        )


def load_xgboost(
    directory: Path, model_report: dict[str, Any], threshold: float
) -> Any:
    """Load only an artifact from the user's own local experiment."""
    if model_report.get("artifact") != "xgboost.joblib":
        raise ValueError("Unexpected XGBoost artifact name.")
    path = directory / "xgboost.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest() != model_report["artifact_sha256"]:
        raise ValueError("XGBoost artifact checksum differs from the manifest.")
    library = model_report["estimator_library"]
    if library.get("package") != "xgboost" or version("xgboost") != library["version"]:
        raise ValueError("XGBoost package version differs from the saved experiment.")
    bundle = joblib.load(path)
    if (
        bundle.get("model_name") != "xgboost"
        or bundle.get("task") != "classification"
        or bundle.get("target") != "liked"
        or bundle.get("positive_class") != 1
        or bundle.get("threshold") != threshold
        or tuple(bundle.get("feature_columns", ())) != FEATURE_COLUMNS
        or bundle.get("estimator_library") != library
        or bundle.get("scikit_learn_version") != sklearn.__version__
    ):
        raise ValueError("XGBoost artifact metadata differs from the contract.")
    return bundle["estimator"]


def compare_policies(
    config: dict[str, Any],
    classification: dict[str, Any],
    percentage: int,
    source_run: str,
    repetitions: int,
) -> dict[str, Any]:
    """Reproduce validation predictions, compare fixed policies and never read test."""
    started = perf_counter()
    seed = config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", source_run):
        raise ValueError("Invalid classification run name.")
    root = resolve_path(config["dataset"]["run_directory"])
    report_root = resolve_path(config["reports"]["directory"])
    manifest = load_feature_manifest(root, config["dataset"]["expected_rows"])
    manifest_hash = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    audit_path, audit = matching_audit(report_root, percentage, seed, manifest_hash)
    rows = audit["partitions"]["validation"]["sample_rows"]
    metadata = {
        "sample_percentage": percentage,
        "seed": seed,
        "validation_rows": rows,
        "feature_manifest_sha256": manifest_hash,
        "dataset_audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
    }
    baseline_path = report_root / f"baselines_{percentage:03d}pct.json"
    baseline_hash = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    baseline_report = verify_baseline_report(baseline_path, metadata)
    smoothing = baseline_report["smoothing_strength"]
    directory = resolve_path(classification["artifacts"]["directory"]) / source_run
    source_path = directory / "manifest.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    verify_source(source, metadata, classification, baseline_hash)
    model_report = source["models"]["xgboost"]
    estimator = load_xgboost(directory, model_report, classification["threshold"])

    with duckdb.connect(
        config={
            "threads": config["resources"]["threads"],
            "memory_limit": config["resources"]["memory_limit"],
        }
    ) as connection:
        register_source(connection, root, manifest, "validation")
        view = register_sample(connection, "validation", percentage, seed)
        matrix, labels = load_matrix(connection, view, "classification", rows)
        context = connection.execute(
            classification_context_sql(view, smoothing)
        ).fetchnumpy()
        user_ids = connection.execute(
            f"SELECT userId FROM {quote_identifier(view)} "
            "ORDER BY userId, movieId, timestamp"
        ).fetchnumpy()["userId"]

    for values in (*context.values(), user_ids):
        if np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)):
            raise ValueError("Validation context contains missing values.")
        if np.asarray(values).shape != (rows,):
            raise ValueError("Validation context row count differs from audit.")
    verify_context(context, matrix, labels)
    if len(np.unique(user_ids)) != audit["partitions"]["validation"]["sample_users"]:
        raise ValueError("Validation user count differs from the dataset audit.")

    with threadpool_limits(limits=config["resources"]["threads"]):
        direct = positive_probabilities(estimator, matrix)
    del estimator, matrix

    baseline_results = verify_classification_baselines(
        baseline_report, labels, context, classification
    )
    reference_auc = max(
        baseline_results, key=lambda name: baseline_results[name]["roc_auc"]
    )
    reference_loss = min(
        baseline_results, key=lambda name: baseline_results[name]["log_loss"]
    )
    reproduced = evaluate_probabilities(labels, direct, context, classification)
    for key in ("roc_auc", "average_precision", "log_loss", "brier_score"):
        if not np.isclose(reproduced[key], model_report[key], rtol=1e-6, atol=1e-9):
            raise ValueError(f"Saved XGBoost metric could not be reproduced: {key}.")

    results = {}
    for name, p in policy_predictions(direct, context).items():
        metrics = evaluate_probabilities(labels, p, context, classification)
        results[name] = {
            **metrics,
            "changed_predictions": int(np.count_nonzero(p != direct)),
            "auc_delta_vs_best_baseline": (
                metrics["roc_auc"] - baseline_results[reference_auc]["roc_auc"]
            ),
            "auc_delta_vs_direct": metrics["roc_auc"] - reproduced["roc_auc"],
            "paired_vs_direct": paired_probability_bootstrap(
                labels,
                direct,
                p,
                user_ids,
                repetitions=repetitions,
                seed=seed,
            ),
            "paired_vs_log_loss_baseline": paired_probability_bootstrap(
                labels,
                context[f"clf_{reference_loss}"],
                p,
                user_ids,
                repetitions=repetitions,
                seed=seed,
            ),
        }
    return {
        "status": "passed",
        "task": "classification",
        "evaluation_partition": "validation",
        "test_evaluated": False,
        "selection_scope": "exploratory; policies motivated by validation diagnostics",
        "bootstrap_scope": (
            "conditional user-cluster uncertainty for log loss and Brier score only"
        ),
        **metadata,
        "classification_threshold": classification["threshold"],
        "calibration_bins": classification["calibration_bins"],
        "baseline_report_sha256": baseline_hash,
        "baseline_smoothing": smoothing,
        "source_run": source_run,
        "source_manifest_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "source_artifact_sha256": model_report["artifact_sha256"],
        "baselines": baseline_results,
        "best_auc_baseline": reference_auc,
        "best_log_loss_baseline": reference_loss,
        "policies": results,
        "highest_roc_auc_policy": max(
            results, key=lambda name: results[name]["roc_auc"]
        ),
        "lowest_log_loss_policy": min(
            results, key=lambda name: results[name]["log_loss"]
        ),
        "elapsed_seconds": round(perf_counter() - started, 4),
        "process_peak_memory_mib": round(peak_memory_mib(), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument(
        "--classification-config", default="configs/classification.yaml"
    )
    parser.add_argument("--sample-percentage", type=int, default=10)
    parser.add_argument("--source-run")
    parser.add_argument("--repetitions", type=int, default=2000)
    parser.add_argument("--run-name")
    args = parser.parse_args()
    config = load_model_config(args.config)
    classification = load_classification_config(args.classification_config)
    source = args.source_run or f"classification_{args.sample_percentage:03d}pct"
    name = args.run_name or f"classification_policies_{args.sample_percentage:03d}pct"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("Invalid policy report name.")
    output = resolve_path(config["reports"]["directory"]) / f"{name}.json"
    if output.exists():
        raise FileExistsError(f"Report already exists: {output}")
    report = compare_policies(
        config, classification, args.sample_percentage, source, args.repetitions
    )
    write_report(report, output)
    print(f"Validation interactions: {report['validation_rows']:,}")
    print(
        f"{'Policy':32s} {'ROC-AUC':>9s} {'AP':>9s} {'F1':>9s} "
        f"{'Log loss':>9s} {'Brier':>9s} {'ECE':>9s}"
    )
    for name, metrics in report["policies"].items():
        print(
            f"{name:32s} {metrics['roc_auc']:9.5f} "
            f"{metrics['average_precision']:9.5f} {metrics['f1']:9.5f} "
            f"{metrics['log_loss']:9.5f} {metrics['brier_score']:9.5f} "
            f"{metrics['calibration']['expected_calibration_error']:9.5f}"
        )
    print("\nPAIRED USER-CLUSTER BOOTSTRAP: policy minus direct XGBoost")
    print(f"{'Policy':32s} {'Log loss delta':>15s} {'95% CI':>24s}")
    for name, metrics in report["policies"].items():
        item = metrics["paired_vs_direct"]["log_loss"]
        interval = f"[{item['ci95_lower']:.5f}, {item['ci95_upper']:.5f}]"
        print(f"{name:32s} {item['delta']:15.5f} {interval:>24s}")
    print(
        json.dumps(
            {
                "status": report["status"],
                "highest_roc_auc_policy": report["highest_roc_auc_policy"],
                "lowest_log_loss_policy": report["lowest_log_loss_policy"],
                "elapsed_seconds": report["elapsed_seconds"],
                "process_peak_memory_mib": report["process_peak_memory_mib"],
                "report": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
