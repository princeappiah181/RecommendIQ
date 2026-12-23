"""Evaluate ranking baselines on observed validation interactions only."""

import argparse
import hashlib
from time import perf_counter
from typing import Any

import duckdb

from src.evaluation.ranking_metrics import (
    prepare_ranking_cohort,
    ranking_metrics,
    validate_cutoffs,
)
from src.models.baselines import matching_audit, validate_settings
from src.models.dataset import (
    load_feature_manifest,
    load_model_config,
    quote_identifier,
    register_sample,
    register_source,
    validate_sampling,
)
from src.models.prepare import write_report
from src.utils.config import resolve_path

RANKING_MODELS = (
    "random_seeded",
    "movie_popularity",
    "movie_mean_shrunk",
    "movie_rate_shrunk",
    "genre_affinity",
    "hybrid_movie_affinity",
)


def ranking_prediction_sql(view: str, smoothing: float, seed: int) -> str:
    """Score every judged movie with frozen training-derived predictors."""
    validate_sampling(100, seed)
    validate_settings(smoothing, 0.5)
    alpha = float(smoothing)
    source = quote_identifier(view)
    return f"""
        WITH candidates AS (
            SELECT userId, movieId, liked, relevance,
                movie_rating_count,
                (movie_rating_count * movie_mean_rating + {alpha} * global_mean_rating)
                    / (movie_rating_count + {alpha}) AS movie_mean,
                (movie_rating_count * movie_positive_ratio
                    + {alpha} * global_positive_ratio)
                    / (movie_rating_count + {alpha}) AS movie_rate,
                CASE WHEN affinity_seen_genre_count > 0 THEN affinity_rating_weighted
                ELSE (user_rating_count * user_mean_rating + {alpha} * global_mean_rating)
                    / (user_rating_count + {alpha}) END AS affinity_mean
            FROM {source}
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY userId, movieId ORDER BY timestamp DESC
            ) = 1
        )
        SELECT userId, movieId, liked, relevance,
            CAST(HASH(CAST(userId AS VARCHAR) || ':' ||
                CAST(movieId AS VARCHAR) || ':{seed}') AS DOUBLE) AS random_seeded,
            movie_rating_count AS movie_popularity,
            movie_mean AS movie_mean_shrunk,
            movie_rate AS movie_rate_shrunk,
            affinity_mean AS genre_affinity,
            (movie_mean + affinity_mean) / 2.0 AS hybrid_movie_affinity
        FROM candidates
    """


def evaluate_ranking_baselines(
    config: dict[str, Any],
    percentage: int,
    cutoffs: tuple[int, ...] = (5, 10, 20),
    smoothing: float = 10.0,
) -> dict[str, Any]:
    """Evaluate a fixed cohort without treating unobserved items as negatives."""
    started = perf_counter()
    seed = config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    cutoffs = validate_cutoffs(cutoffs)
    validate_settings(smoothing, 0.5)

    root = resolve_path(config["dataset"]["run_directory"])
    manifest = load_feature_manifest(root, config["dataset"]["expected_rows"])
    manifest_hash = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    audit_path, audit = matching_audit(
        resolve_path(config["reports"]["directory"]), percentage, seed, manifest_hash
    )
    with duckdb.connect(
        config={
            "threads": config["resources"]["threads"],
            "memory_limit": config["resources"]["memory_limit"],
        }
    ) as connection:
        register_source(connection, root, manifest, "validation")
        view = register_sample(connection, "validation", percentage, seed)
        count = connection.execute(
            f"SELECT COUNT(*) FROM {quote_identifier(view)}"
        ).fetchone()[0]
        if count != audit["partitions"]["validation"]["sample_rows"]:
            raise ValueError("Validation sample row count differs from the audit.")
        values = connection.execute(
            ranking_prediction_sql(view, smoothing, seed)
        ).fetchnumpy()

    cohort = prepare_ranking_cohort(
        values["userId"],
        values["movieId"],
        values["relevance"],
        values["liked"],
        cutoffs,
    )
    if cohort.input_rows > count:
        raise ValueError("Candidate generation expanded the validation sample.")
    if (
        cohort.diagnostics["candidate_users"]
        != audit["partitions"]["validation"]["sample_users"]
    ):
        raise ValueError("Candidate users differ from the validation audit.")
    results = {name: ranking_metrics(cohort, values[name]) for name in RANKING_MODELS}
    return {
        "status": "passed",
        "evaluation_partition": "validation",
        "test_evaluated": False,
        "evaluation_scope": "observed held-out movie reranking, not full-catalog retrieval",
        "candidate_selection": "latest observed validation interaction per user/movie",
        "unobserved_movies_included": False,
        "eligibility": "at least max(K) unique candidates and one liked movie",
        "metric_averaging": "macro average across the same eligible users",
        "graded_gain": "2^relevance - 1",
        "binary_relevance": "liked = 1 (rating >= 4.0)",
        "score_tie_breaker": "ascending movieId",
        "feature_manifest_sha256": manifest_hash,
        "dataset_audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        "duckdb_version": duckdb.__version__,
        "sample_percentage": percentage,
        "seed": seed,
        "smoothing_strength": smoothing,
        "hybrid_movie_weight": 0.5,
        "cutoffs": list(cutoffs),
        "validation_interactions": count,
        "duplicate_candidate_rows_removed": count - cohort.input_rows,
        "cohort": cohort.diagnostics,
        "models": results,
        "elapsed_seconds": round(perf_counter() - started, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--sample-percentage", type=int)
    parser.add_argument("--smoothing", type=float, default=10.0)
    parser.add_argument("--cutoffs", nargs="+", type=int, default=[5, 10, 20])
    args = parser.parse_args()
    config = load_model_config(args.config)
    percentage = (
        config["sampling"]["default_percentage"]
        if args.sample_percentage is None
        else args.sample_percentage
    )
    report = evaluate_ranking_baselines(
        config, percentage, tuple(args.cutoffs), args.smoothing
    )
    output = (
        resolve_path(config["reports"]["directory"])
        / f"ranking_baselines_{percentage:03d}pct.json"
    )
    write_report(report, output)
    cohort = report["cohort"]
    print(f"Validation interactions: {report['validation_interactions']:,}")
    print(f"Unique candidates: {cohort['candidate_rows']:,}")
    print(f"Candidate users: {cohort['candidate_users']:,}")
    print(f"Eligible users: {cohort['eligible_users']:,}")
    print(f"Eligible user coverage: {100 * cohort['eligible_user_fraction']:.2f}%")
    print(
        f"Duplicate candidates removed: {report['duplicate_candidate_rows_removed']:,}"
    )
    for k in report["cutoffs"]:
        print(f"\nOBSERVED VALIDATION RERANKING @ {k}")
        print(f"{'Model':26s} {'NDCG':>10s} {'Precision':>10s} {'Recall':>10s}")
        for name, metrics in report["models"].items():
            values = metrics[str(k)]
            print(
                f"{name:26s} {values['ndcg']:10.5f} "
                f"{values['precision']:10.5f} {values['recall']:10.5f}"
            )
    print(f"\nRuntime: {report['elapsed_seconds']:.4f} s")
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
