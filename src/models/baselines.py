"""Evaluate statistical baselines from frozen training-only feature statistics."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import duckdb

from src.evaluation.baseline_metrics import classification_metrics, regression_metrics
from src.models.dataset import (
    CONTRACT_VERSION,
    load_feature_manifest,
    load_model_config,
    quote_identifier,
    register_sample,
    register_source,
    validate_sampling,
)
from src.models.prepare import write_report
from src.utils.config import resolve_path

REGRESSION_MODELS = (
    "global_mean",
    "user_mean_shrunk",
    "movie_mean_shrunk",
    "user_movie_bias",
    "genre_affinity",
)
CLASSIFICATION_MODELS = (
    "global_rate",
    "user_rate_shrunk",
    "movie_rate_shrunk",
    "user_movie_average",
    "genre_affinity",
)


def validate_settings(smoothing: float, threshold: float) -> None:
    """Require a positive prior strength and a valid classification threshold."""
    if not math.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("Smoothing strength must be positive and finite.")
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Classification threshold must be in (0, 1).")


def prediction_sql(view: str, smoothing: float) -> str:
    """Build narrow predictions using only training-derived predictor columns.

    The label columns are passed through for evaluation only. Smoothing toward
    the global prior provides a defined prediction for new users and movies.
    """
    validate_settings(smoothing, 0.5)
    alpha = float(smoothing)
    source = quote_identifier(view)
    return f"""
        WITH priors AS (
            SELECT rating, liked,
                user_is_cold, movie_is_cold, affinity_seen_genre_count,
                global_mean_rating AS global_mean,
                global_positive_ratio AS global_rate,
                (user_rating_count * user_mean_rating + {alpha} * global_mean_rating)
                    / (user_rating_count + {alpha}) AS user_mean,
                (movie_rating_count * movie_mean_rating + {alpha} * global_mean_rating)
                    / (movie_rating_count + {alpha}) AS movie_mean,
                (user_rating_count * user_positive_ratio
                    + {alpha} * global_positive_ratio)
                    / (user_rating_count + {alpha}) AS user_rate,
                (movie_rating_count * movie_positive_ratio
                    + {alpha} * global_positive_ratio)
                    / (movie_rating_count + {alpha}) AS movie_rate,
                affinity_rating_weighted,
                affinity_positive_ratio
            FROM {source}
        )
        SELECT rating, liked, user_is_cold, movie_is_cold,
            global_mean AS reg_global_mean,
            user_mean AS reg_user_mean_shrunk,
            movie_mean AS reg_movie_mean_shrunk,
            GREATEST(0.5, LEAST(5.0, user_mean + movie_mean - global_mean))
                AS reg_user_movie_bias,
            CASE WHEN affinity_seen_genre_count > 0 THEN affinity_rating_weighted
                ELSE user_mean END AS reg_genre_affinity,
            global_rate AS clf_global_rate,
            user_rate AS clf_user_rate_shrunk,
            movie_rate AS clf_movie_rate_shrunk,
            (user_rate + movie_rate) / 2.0 AS clf_user_movie_average,
            CASE WHEN affinity_seen_genre_count > 0 THEN affinity_positive_ratio
                ELSE user_rate END AS clf_genre_affinity
        FROM priors
    """


def matching_audit(
    directory: Path, percentage: int, seed: int, manifest_hash: str
) -> tuple[Path, dict[str, Any]]:
    """Require the corresponding passed model preparation audit."""
    path = directory / f"dataset_audit_{percentage:03d}pct.json"
    audit = json.loads(path.read_text(encoding="utf-8"))
    if (
        audit.get("status") != "passed"
        or audit.get("contract_version") != CONTRACT_VERSION
        or audit.get("sample_percentage") != percentage
        or audit.get("seed") != seed
        or audit.get("feature_manifest_sha256") != manifest_hash
        or audit.get("duckdb_version") != duckdb.__version__
    ):
        raise ValueError("Dataset audit does not match the requested feature sample.")
    validation = audit["partitions"]["validation"]
    if (
        validation["sample_rows"] <= 0
        or validation["invalid_feature_rows"]
        or validation["invalid_target_or_metadata_rows"]
    ):
        raise ValueError("A clean, nonempty validation sample is required.")
    return path, audit


def evaluate_baselines(
    config: dict[str, Any],
    percentage: int,
    smoothing: float = 10.0,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate fixed baselines on the matching validation sample, not test."""
    started = perf_counter()
    seed = config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    validate_settings(smoothing, threshold)
    root = resolve_path(config["dataset"]["run_directory"])
    manifest = load_feature_manifest(root, config["dataset"]["expected_rows"])
    manifest_hash = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    audits = resolve_path(config["reports"]["directory"])
    audit_path, audit = matching_audit(audits, percentage, seed, manifest_hash)

    # Only the narrow prediction matrix enters Python, not the full feature matrix.
    with duckdb.connect(
        config={
            "threads": config["resources"]["threads"],
            "memory_limit": config["resources"]["memory_limit"],
        }
    ) as connection:
        register_source(connection, root, manifest, "validation")
        view = register_sample(connection, "validation", percentage, seed)
        values = connection.execute(prediction_sql(view, smoothing)).fetchnumpy()

    rows = len(values["rating"])
    if rows != audit["partitions"]["validation"]["sample_rows"]:
        raise ValueError("Validation sample row count differs from the audit.")
    regression = {
        name: regression_metrics(values["rating"], values[f"reg_{name}"])
        for name in REGRESSION_MODELS
    }
    classification = {
        name: classification_metrics(
            values["liked"], values[f"clf_{name}"], threshold=threshold
        )
        for name in CLASSIFICATION_MODELS
    }
    return {
        "status": "passed",
        "evaluation_partition": "validation",
        "test_evaluated": False,
        "feature_manifest_sha256": manifest_hash,
        "dataset_audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        "duckdb_version": duckdb.__version__,
        "sample_percentage": percentage,
        "seed": seed,
        "validation_rows": rows,
        "validation_users": audit["partitions"]["validation"]["sample_users"],
        "training_statistics_scope": "full chronological training partition",
        "smoothing_strength": smoothing,
        "classification_threshold": threshold,
        "cold_start": {
            "cold_user_rows": int(values["user_is_cold"].sum()),
            "cold_movie_rows": int(values["movie_is_cold"].sum()),
        },
        "regression": regression,
        "classification": classification,
        "elapsed_seconds": round(perf_counter() - started, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--sample-percentage", type=int)
    parser.add_argument("--smoothing", type=float, default=10.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    config = load_model_config(args.config)
    percentage = (
        config["sampling"]["default_percentage"]
        if args.sample_percentage is None
        else args.sample_percentage
    )
    report = evaluate_baselines(config, percentage, args.smoothing, args.threshold)
    output = (
        resolve_path(config["reports"]["directory"])
        / f"baselines_{percentage:03d}pct.json"
    )
    write_report(report, output)
    print(f"Validation rows: {report['validation_rows']:,}")
    print(f"Validation users: {report['validation_users']:,}")
    print("\nRATING REGRESSION")
    print(f"{'Model':26s} {'RMSE':>10s} {'MAE':>10s}")
    for name, metrics in report["regression"].items():
        print(f"{name:26s} {metrics['rmse']:10.5f} {metrics['mae']:10.5f}")
    print("\nPREFERENCE CLASSIFICATION")
    print(f"{'Model':26s} {'ROC-AUC':>10s} {'AP':>10s} {'F1':>10s} {'Log loss':>10s}")
    for name, metrics in report["classification"].items():
        auc = metrics["roc_auc"]
        ap = metrics["average_precision"]
        auc_text = f"{auc:.5f}" if auc is not None else "N/A"
        ap_text = f"{ap:.5f}" if ap is not None else "N/A"
        print(
            f"{name:26s} {auc_text:>10s} {ap_text:>10s} "
            f"{metrics['f1']:10.5f} {metrics['log_loss']:10.5f}"
        )
    print(f"\nRuntime: {report['elapsed_seconds']:.4f} s")
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
