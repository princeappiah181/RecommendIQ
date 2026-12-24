"""Score retrieved catalog candidates using the frozen selected model policies."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from src.data.ingest import sql_literal
from src.evaluation.ranking_diagnostics import (
    paired_ndcg_bootstrap,
    per_user_percentile,
)
from src.evaluation.retrieval_metrics import RetrievalAccumulator
from src.features.resources import ensure_disk_capacity, peak_memory_mib
from src.models.baselines import matching_audit
from src.models.candidate_features import (
    CANDIDATE_SCHEMA,
    POLICY,
    validate_feature_rows,
    verify_retrieval_metrics,
)
from src.models.classification_policies import load_xgboost, verify_source
from src.models.collaborative_retrieval import digest
from src.models.compare_ranking import (
    read_json,
    regression_scores,
    safe_name,
    trusted_bundle,
    validate_selection,
    verify_validation_source,
)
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
from src.models.residual_regression import feature_subset
from src.models.retrieval import grouped_history
from src.models.train_classification import (
    load_classification_config,
    positive_probabilities,
)
from src.models.train_ranking import load_ranking_config
from src.models.training_data import verify_baseline_report
from src.utils.config import resolve_path

COMPONENTS = (
    "selected_residual_regression",
    "selected_preference_classifier",
    "xgboost_ranker",
)
FUSION = "fusion_rating_preference_ranker"
RETRIEVAL = "retrieval_order"
METHODS = (RETRIEVAL, *COMPONENTS, FUSION)
SELECTION_PERCENTAGE = 10


def require_fields(document, expected, label):
    """Fail closed on missing or divergent provenance fields."""
    mismatches = [key for key, value in expected.items() if document.get(key) != value]
    if mismatches:
        raise ValueError(f"{label} contract differs: {', '.join(mismatches)}")


def load_selected_models(config, reports, feature_hash):
    """Verify the frozen 10% selections even for a smaller inference pilot."""
    seed = config["sampling"]["seed"]
    audit_path, audit = matching_audit(
        reports, SELECTION_PERCENTAGE, seed, feature_hash
    )
    metadata = {
        "sample_percentage": SELECTION_PERCENTAGE,
        "seed": seed,
        "validation_rows": audit["partitions"]["validation"]["sample_rows"],
        "feature_manifest_sha256": feature_hash,
        "dataset_audit_sha256": digest(audit_path),
    }
    baseline_path = reports / "baselines_010pct.json"
    baseline = verify_baseline_report(baseline_path, metadata)
    smoothing = baseline["smoothing_strength"]
    classification = load_classification_config()
    ranking = load_ranking_config()
    artifacts = resolve_path(ranking["artifacts"]["directory"])
    paths = {
        name: reports / f"{name}_selection.json"
        for name in ("regression", "classification", "ranking")
    }
    selections = {name: read_json(path) for name, path in paths.items()}
    reg = selections["regression"]
    cls = selections["classification"]
    rank = selections["ranking"]
    for name, task in (
        ("regression", "rating_regression"),
        ("classification", "preference_classification"),
        ("ranking", "ranking"),
    ):
        validate_selection(selections[name], metadata, task)
    require_fields(
        reg,
        {
            "model_name": "residual_history_affinity",
            "user_cold_policy": "use_baseline",
            "baseline_smoothing": smoothing,
        },
        "Regression selection",
    )
    require_fields(
        cls,
        {
            "selected_policy": "cold_user_movie_rate",
            "warm_user_policy": "xgboost",
            "cold_user_policy": "movie_rate_shrunk",
            "baseline_smoothing": smoothing,
            "classification_threshold": classification["threshold"],
        },
        "Classification selection",
    )
    require_fields(
        rank,
        {
            "selected_policy": FUSION,
            "baseline_smoothing": smoothing,
            "fusion_method": "per_user_percentile_average",
            "fusion_components": list(COMPONENTS),
            "fusion_weights": [1.0 / 3.0] * 3,
            "selection_metric": "ndcg@10",
            "regression_selection_sha256": digest(paths["regression"]),
            "classification_selection_sha256": digest(paths["classification"]),
            "regression_artifact_sha256": reg["artifact_sha256"],
            "classification_artifact_sha256": cls["source_artifact_sha256"],
        },
        "Ranking selection",
    )
    comparison_path = reports / "ranking_comparison_010pct.json"
    if digest(comparison_path) != rank["comparison_report_sha256"]:
        raise ValueError("Ranking comparison checksum differs from selection.")
    comparison = read_json(comparison_path)
    verify_validation_source(comparison, metadata)
    require_fields(
        comparison,
        {
            "regression_selection_sha256": rank["regression_selection_sha256"],
            "classification_selection_sha256": rank["classification_selection_sha256"],
            "regression_artifact_sha256": reg["artifact_sha256"],
            "classification_artifact_sha256": cls["source_artifact_sha256"],
            "ranking_manifest_sha256": rank["ranking_manifest_sha256"],
            "ranker_artifact_sha256": rank["ranker_artifact_sha256"],
            "ranking_run": rank["ranking_run"],
            "baseline_smoothing": smoothing,
        },
        "Ranking comparison",
    )
    if comparison["policies"][FUSION]["metrics"] != rank["validation_metrics"]:
        raise ValueError("Selected ranking metrics differ from comparison.")

    reg_dir = artifacts / safe_name(reg["run_name"])
    reg_manifest = read_json(reg_dir / "manifest.json")
    verify_validation_source(reg_manifest, metadata)
    reg_info = reg_manifest["models"]["residual_history_affinity"]
    subset, _ = feature_subset("history_affinity")
    require_fields(
        reg_manifest,
        {
            "baseline_report_sha256": digest(baseline_path),
            "baseline_smoothing": smoothing,
        },
        "Regression manifest",
    )
    require_fields(
        reg_info,
        {
            "artifact_sha256": reg["artifact_sha256"],
            "metrics": reg["validation_metrics"],
        },
        "Regression model",
    )
    if tuple(reg["feature_columns"]) != subset:
        raise ValueError("Selected regression feature subset differs.")
    reg_bundle = trusted_bundle(
        reg_dir, "residual_history_affinity", reg_info, "residual_regression", subset
    )
    require_fields(
        reg_bundle,
        {
            "statistical_baseline": "user_movie_bias",
            "baseline_smoothing": smoothing,
            "user_cold_policy": "use_baseline",
        },
        "Regression bundle",
    )
    if tuple(reg_bundle["full_feature_columns"]) != FEATURE_COLUMNS or tuple(
        reg_bundle["prediction_bounds"]
    ) != (0.5, 5.0):
        raise ValueError("Selected residual feature contract or bounds differ.")

    cls_dir = artifacts / safe_name(cls["source_run"])
    cls_manifest_path = cls_dir / "manifest.json"
    cls_manifest = read_json(cls_manifest_path)
    verify_source(cls_manifest, metadata, classification, digest(baseline_path))
    cls_info = cls_manifest["models"]["xgboost"]
    policy_path = reports / "classification_policies_010pct.json"
    if digest(policy_path) != cls["policy_report_sha256"]:
        raise ValueError("Classification policy report checksum differs.")
    policy_report = read_json(policy_path)
    verify_validation_source(policy_report, metadata)
    require_fields(
        policy_report,
        {
            "source_manifest_sha256": digest(cls_manifest_path),
            "source_artifact_sha256": cls["source_artifact_sha256"],
        },
        "Classification policy",
    )
    if (
        cls_info["artifact_sha256"] != cls["source_artifact_sha256"]
        or policy_report["policies"]["cold_user_movie_rate"]
        != cls["validation_metrics"]
    ):
        raise ValueError("Classification selection differs from its experiment.")
    classifier = load_xgboost(cls_dir, cls_info, classification["threshold"])

    rank_dir = artifacts / safe_name(rank["ranking_run"])
    rank_manifest_path = rank_dir / "manifest.json"
    if digest(rank_manifest_path) != rank["ranking_manifest_sha256"]:
        raise ValueError("Ranking manifest checksum differs from selection.")
    rank_manifest = read_json(rank_manifest_path)
    verify_validation_source(rank_manifest, metadata)
    require_fields(
        rank_manifest,
        {
            "task": "ranking",
            "feature_columns": list(FEATURE_COLUMNS),
            "cutoffs": ranking["cutoffs"],
            "ranking_baseline_sha256": digest(
                reports / "ranking_baselines_010pct.json"
            ),
        },
        "Ranking manifest",
    )
    rank_info = rank_manifest["models"]["xgboost_ranker"]
    if rank_info["artifact_sha256"] != rank["ranker_artifact_sha256"]["xgboost_ranker"]:
        raise ValueError("Selected ranker checksum differs from its manifest.")
    rank_bundle = trusted_bundle(
        rank_dir, "xgboost_ranker", rank_info, "ranking", FEATURE_COLUMNS
    )
    provenance = {
        "selection_sample_percentage": SELECTION_PERCENTAGE,
        "selection_dataset_audit_sha256": metadata["dataset_audit_sha256"],
        "selection_sha256": {name: digest(path) for name, path in paths.items()},
        "comparison_report_sha256": digest(comparison_path),
        "model_artifact_sha256": {
            "residual_history_affinity": reg_info["artifact_sha256"],
            "xgboost": cls_info["artifact_sha256"],
            "xgboost_ranker": rank_info["artifact_sha256"],
        },
        "model_manifest_sha256": {
            "regression": digest(reg_dir / "manifest.json"),
            "classification": digest(cls_manifest_path),
            "ranking": digest(rank_manifest_path),
        },
        "baseline_smoothing": smoothing,
        "fusion_components": list(COMPONENTS),
        "fusion_weights": rank["fusion_weights"],
    }
    return reg_bundle, classifier, rank_bundle["estimator"], provenance


def load_candidate_manifest(directory, reports, percentage, metadata, audit):
    """Verify the immutable feature artifact and matching retrieval provenance."""
    manifest_path = directory / "manifest.json"
    report_path = reports / f"candidate_features_{percentage:03d}pct.json"
    if digest(manifest_path) != digest(report_path):
        raise ValueError("Candidate feature report differs from artifact manifest.")
    candidate = read_json(manifest_path)
    expected = audit["partitions"]["validation"]
    require_fields(
        candidate,
        {
            "status": "passed",
            "task": "catalog_candidate_features",
            "evaluation_partition": "validation",
            "test_evaluated": False,
            "sample_percentage": percentage,
            "seed": metadata["seed"],
            "feature_manifest_sha256": metadata["feature_manifest_sha256"],
            "dataset_audit_sha256": metadata["dataset_audit_sha256"],
            "policy": POLICY,
            "candidate_budget": 200,
            "query_timestamp_policy": "one_second_after_training_end",
            "query_users": expected["sample_users"],
            "predictor_count": len(FEATURE_COLUMNS),
            "output_columns": len(CANDIDATE_SCHEMA),
            "schema": [list(item) for item in CANDIDATE_SCHEMA],
            "feature_columns": list(FEATURE_COLUMNS),
            "targets_in_candidate_artifact": [],
            "retrieval_metrics_reproduced": True,
            "artifact": "candidates.parquet",
        },
        "Candidate manifest",
    )
    require_fields(
        candidate["observed_feature_parity"],
        {
            "passed": True,
            "rows": expected["sample_rows"],
            "feature_count": len(FEATURE_COLUMNS),
            "feature_mismatches": 0,
        },
        "Candidate feature parity",
    )
    if candidate["query_timestamp"] != candidate["train_max_timestamp"] + 1:
        raise ValueError("Candidate query timestamp differs from the frozen boundary.")
    selection_path = reports / "retrieval_selection.json"
    if digest(selection_path) != candidate["retrieval_selection_sha256"]:
        raise ValueError("Retrieval selection changed after candidate generation.")
    selection = read_json(selection_path)
    require_fields(
        selection,
        {
            "status": "selected_on_validation",
            "selected_policy": POLICY,
            "candidate_budget": candidate["candidate_budget"],
            "feature_manifest_sha256": metadata["feature_manifest_sha256"],
            "artifact_manifest_sha256": candidate["artifact_manifest_sha256"],
            "factor_artifact_sha256": candidate["factor_artifact_sha256"],
            "test_evaluated": False,
        },
        "Retrieval selection",
    )
    hybrid_path = reports / f"hybrid_retrieval_{percentage:03d}pct.json"
    if digest(hybrid_path) != candidate["hybrid_report_sha256"]:
        raise ValueError("Hybrid benchmark changed after candidate generation.")
    verify_retrieval_metrics(
        candidate["retrieval_metrics"],
        read_json(hybrid_path)["methods"][POLICY],
        candidate["candidate_budget"],
    )
    path = directory / candidate["artifact"]
    if (
        digest(path) != candidate["candidate_artifact_sha256"]
        or path.stat().st_size != candidate["candidate_artifact_size_bytes"]
    ):
        raise ValueError("Candidate feature artifact checksum or size differs.")
    return candidate, path, digest(manifest_path)


def checked_vector(values, rows, name, dtype=None):
    if np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)):
        raise ValueError(f"Masked values in {name}.")
    vector = np.asarray(values, dtype=dtype)
    if vector.shape != (rows,) or not np.isfinite(vector).all():
        raise ValueError(f"Invalid vector: {name}.")
    return vector


def load_candidate_matrix(connection, rows, smoothing):
    """Load sorted float32 predictors and full-precision training-derived priors."""
    if rows < 1 or not np.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("Invalid candidate count or smoothing.")
    alpha = float(smoothing)
    projection = ", ".join(
        f"CAST({quote_identifier(name)} AS FLOAT) AS {quote_identifier(name)}"
        for name in FEATURE_COLUMNS
    )
    # These are the same priors as baseline_context_sql and classification_context_sql.
    # No rating, liked or relevance target is projected or registered.
    values = connection.execute(f"""
        SELECT userId, movieId, timestamp, retrieval_rank, {projection},
            c.user_is_cold AS cold_flag,
            GREATEST(0.5, LEAST(5.0,
                (c.user_rating_count * c.user_mean_rating + {alpha} * c.global_mean_rating)
                    / (c.user_rating_count + {alpha})
                + (c.movie_rating_count * c.movie_mean_rating + {alpha} * c.global_mean_rating)
                    / (c.movie_rating_count + {alpha})
                - c.global_mean_rating
            )) AS base_rating,
            (c.movie_rating_count * c.movie_positive_ratio + {alpha} * c.global_positive_ratio)
                / (c.movie_rating_count + {alpha}) AS base_preference
        FROM candidate_input c
        ORDER BY userId, movieId, timestamp
    """).fetchnumpy()
    matrix = np.empty((rows, len(FEATURE_COLUMNS)), dtype=np.float32)
    for index, name in enumerate(FEATURE_COLUMNS):
        matrix[:, index] = checked_vector(values.pop(name), rows, name, np.float32)
    context = {
        name: checked_vector(vector, rows, name) for name, vector in values.items()
    }
    if not np.isin(context["cold_flag"], (0, 1)).all():
        raise ValueError("Invalid cold-user flags.")
    return matrix, context


def score_candidates(matrix, context, residual_bundle, classifier, ranker):
    """Apply exact frozen routing and equal-weight per-query percentile fusion."""
    rows = len(matrix)
    if matrix.shape != (rows, len(FEATURE_COLUMNS)) or not np.isfinite(matrix).all():
        raise ValueError("Invalid model predictor matrix.")
    users = checked_vector(context["userId"], rows, "userId")
    cold = checked_vector(context["cold_flag"], rows, "cold_flag")
    base_pref = checked_vector(context["base_preference"], rows, "base_preference")
    if not np.isin(cold, (0, 1)).all() or np.any((base_pref < 0.0) | (base_pref > 1.0)):
        raise ValueError("Invalid cold-start routing context.")
    residual = regression_scores(matrix, context["base_rating"], cold, residual_bundle)
    probability = positive_probabilities(classifier, matrix)
    preference = np.where(cold == 1, base_pref, probability)
    ranker_score = checked_vector(
        ranker.predict(matrix), rows, "ranker_score", np.float64
    )
    fusion = (
        per_user_percentile(users, residual)
        + per_user_percentile(users, preference)
        + per_user_percentile(users, ranker_score)
    ) / 3.0
    return {
        RETRIEVAL: -context["retrieval_rank"].astype(np.float64),
        COMPONENTS[0]: residual,
        COMPONENTS[1]: preference,
        COMPONENTS[2]: ranker_score,
        FUSION: fusion,
    }


def rank_orders(context, scores, budget, expected_users, query_timestamp):
    """Conserve every candidate and use the original movie-ID tie break."""
    users = np.asarray(context["userId"])
    movies = np.asarray(context["movieId"])
    original_ranks = np.asarray(context["retrieval_rank"])
    timestamps = np.asarray(context["timestamp"])
    cold = np.asarray(context["cold_flag"])
    if (
        users.ndim != 1
        or not len(users)
        or any(
            x.shape != users.shape for x in (movies, original_ranks, timestamps, cold)
        )
        or np.any(users[1:] < users[:-1])
        or np.any((users[1:] == users[:-1]) & (movies[1:] <= movies[:-1]))
        or np.any(timestamps != query_timestamp)
        or not np.isin(cold, (0, 1)).all()
    ):
        raise ValueError("Invalid candidate query keys or timestamp.")
    unique, starts, sizes = np.unique(users, return_index=True, return_counts=True)
    if len(unique) != expected_users or np.any((sizes < 1) | (sizes > budget)):
        raise ValueError("Candidate query user count or budget differs.")
    for start, size in zip(starts, sizes, strict=True):
        end = start + size
        if not np.array_equal(
            np.sort(original_ranks[start:end]), np.arange(1, size + 1)
        ) or np.any(cold[start:end] != cold[start]):
            raise ValueError("Candidate retrieval ranks or frozen cohort flags differ.")
    if set(scores) != set(METHODS):
        raise ValueError("Missing selected score component.")
    orders = {
        name: np.lexsort((movies, -checked_vector(values, len(users), name), users))
        for name, values in scores.items()
    }
    return unique, starts, sizes, orders


def binary_ndcg(items, positives, cutoff):
    """Catalog NDCG: ideal includes reachable positives missed at retrieval."""
    if not positives or cutoff < 1:
        raise ValueError("NDCG requires known positives and a positive cutoff.")
    # Unobserved or nonpositive items receive zero observed-positive credit;
    # this is not a classification target or a claim of explicit dislike.
    hits = np.fromiter(
        (int(movie) in positives for movie in items[:cutoff]), dtype=np.float64
    )
    discount = 1.0 / np.log2(np.arange(2, cutoff + 2))
    ideal = discount[: min(cutoff, len(positives))].sum()
    return float(np.dot(hits, discount[: len(hits)]) / ideal)


def evaluate_catalog(
    context, grouped, catalog, history, truth, cutoffs, budget, repetitions, seed
):
    """Compare every order on the identical catalog query population."""
    unique, starts, sizes, orders = grouped
    if set(map(int, unique)) != set(truth):
        raise ValueError("Candidate queries differ from validation truth.")
    known_catalog = set(map(int, catalog))
    all_cutoffs = (*cutoffs, budget)
    accumulators = {
        name: RetrievalAccumulator(all_cutoffs, catalog) for name in METHODS
    }
    ndcg = {name: {k: [] for k in cutoffs} for name in METHODS}
    oracle = {k: [] for k in cutoffs}
    eligible_warm = []
    empty = np.array([], dtype=catalog.dtype)
    for user, start, size in zip(unique, starts, sizes, strict=True):
        end = start + size
        user = int(user)
        seen = set(map(int, history.get(user, (empty, empty))[0]))
        movies, labels = truth[user]
        novel = set(map(int, movies[labels == 1])) - seen
        known = novel & known_catalog
        cold = not seen
        if cold != bool(context["cold_flag"][start]):
            raise ValueError(
                "Candidate cold-user status differs from training history."
            )
        if known:
            eligible_warm.append(not cold)
        for name in METHODS:
            indices = orders[name][start:end]
            items = context["movieId"][indices]
            if not np.array_equal(np.sort(indices), np.arange(start, end)):
                raise ValueError("Reranked candidate set differs from retrieved pool.")
            accumulators[name].update(items, known, novel, seen=seen, cold=cold)
            if known:
                for cutoff in cutoffs:
                    ndcg[name][cutoff].append(binary_ndcg(items, known, cutoff))
        if known:
            available = known.intersection(context["movieId"][start:end])
            for cutoff in cutoffs:
                oracle[cutoff].append(binary_ndcg(sorted(available), known, cutoff))
    warm = np.asarray(eligible_warm, dtype=bool)
    if len(warm) < 2:
        raise ValueError("At least two positive-eligible user queries are required.")

    def mean(values):
        return float(np.mean(values)) if len(values) else None

    results = {}
    for name, accumulator in accumulators.items():
        result = accumulator.report()
        for cutoff in cutoffs:
            vector = np.asarray(ndcg[name][cutoff])
            result["metrics"][str(cutoff)].update(
                {
                    "ndcg_known_macro": mean(vector),
                    "warm_ndcg_known_macro": mean(vector[warm]),
                    "cold_ndcg_known_macro": mean(vector[~warm]),
                    "retrieval_oracle_ndcg_known_macro": mean(oracle[cutoff]),
                }
            )
        results[name] = result
    paired = {
        name: paired_ndcg_bootstrap(
            ndcg[RETRIEVAL][10],
            ndcg[name][10],
            repetitions=repetitions,
            seed=seed,
        )
        for name in METHODS
        if name != RETRIEVAL
    }
    # Reordering cannot improve or reduce recall at the full candidate budget.
    full_budget = results[RETRIEVAL]["metrics"][str(budget)]
    for name in METHODS:
        if results[name]["metrics"][str(budget)] != full_budget:
            raise ValueError("Full-budget retrieval metrics changed during reranking.")
    return results, paired


def export_scores(path, context, scores, grouped):
    """Publish every scored candidate in selected recommendation order, no labels."""
    _, _, sizes, orders = grouped
    order = orders[FUSION]
    ranks = np.arange(len(order)) - np.repeat(np.cumsum(sizes) - sizes, sizes) + 1
    table = pa.table(
        {
            "userId": context["userId"][order].astype(np.int32),
            "movieId": context["movieId"][order].astype(np.int32),
            "timestamp": context["timestamp"][order].astype(np.int64),
            "retrieval_rank": context["retrieval_rank"][order].astype(np.int32),
            "user_is_cold": context["cold_flag"][order].astype(np.uint8),
            "rating_prediction": scores[COMPONENTS[0]][order],
            "preference_probability": scores[COMPONENTS[1]][order],
            "ranker_score": scores[COMPONENTS[2]][order],
            "fusion_score": scores[FUSION][order],
            "recommendation_rank": ranks.astype(np.int32),
        }
    )
    pq.write_table(table, path, compression="zstd")
    file = pq.ParquetFile(path)
    if file.metadata.num_rows != len(order) or file.schema_arrow != table.schema:
        raise ValueError("Scored candidate export does not match its schema or count.")
    return table.column_names


def run(percentage: int, repetitions: int) -> dict[str, Any]:
    started = perf_counter()
    config = load_model_config()
    seed = config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    if percentage not in (1, 10):
        raise ValueError(
            "This integration stage supports the verified 1% and 10% runs."
        )
    if repetitions < 100:
        raise ValueError("At least 100 paired bootstrap repetitions are required.")
    root = resolve_path(config["dataset"]["run_directory"])
    manifest = load_feature_manifest(root, config["dataset"]["expected_rows"])
    feature_hash = digest(root / "manifest.json")
    reports = resolve_path(config["reports"]["directory"])
    audit_path, audit = matching_audit(reports, percentage, seed, feature_hash)
    metadata = {
        "seed": seed,
        "feature_manifest_sha256": feature_hash,
        "dataset_audit_sha256": digest(audit_path),
    }
    candidate_dir = (
        resolve_path("data/processed/features/candidates")
        / f"validation_{percentage:03d}pct"
    )
    candidate, candidate_path, candidate_hash = load_candidate_manifest(
        candidate_dir, reports, percentage, metadata, audit
    )
    cutoffs = (5, 10, 20)
    budget = candidate["candidate_budget"]
    rows = candidate["candidate_rows"]
    output_root = resolve_path("data/processed/features/recommendations")
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / f"validation_{percentage:03d}pct"
    report_path = reports / f"catalog_reranking_{percentage:03d}pct.json"
    if destination.exists() or report_path.exists():
        raise FileExistsError("Catalog ranking run exists; preserve or move it first.")
    ensure_disk_capacity(output_root, 3.0)
    print(
        "Verifying frozen regression, preference and ranking artifacts...", flush=True
    )
    residual_bundle, classifier, ranker, provenance = load_selected_models(
        config, reports, feature_hash
    )
    threads = config["resources"]["threads"]
    with TemporaryDirectory(prefix=".catalog_ranking_", dir=output_root) as work:
        stage = Path(work) / "output"
        stage.mkdir()
        with duckdb.connect(
            config={
                "threads": threads,
                "memory_limit": config["resources"]["memory_limit"],
            }
        ) as connection:
            connection.execute(f"""
                CREATE TEMP VIEW candidate_input AS
                SELECT * FROM read_parquet({sql_literal(str(candidate_path))})
            """)
            validate_feature_rows(connection, "candidate_input", CANDIDATE_SCHEMA, rows)
            print(f"Scoring {rows:,} label-free catalog candidates...", flush=True)
            matrix, context = load_candidate_matrix(
                connection, rows, provenance["baseline_smoothing"]
            )
            with threadpool_limits(limits=threads):
                scores = score_candidates(
                    matrix, context, residual_bundle, classifier, ranker
                )
            del matrix, residual_bundle, classifier, ranker
            grouped = rank_orders(
                context,
                scores,
                budget,
                candidate["query_users"],
                candidate["query_timestamp"],
            )
            # Access validation truth only after all selected predictions and rank orders exist.
            print(
                "Evaluating fixed candidate lists against observed validation positives...",
                flush=True,
            )
            train = register_source(connection, root, manifest, "train")
            train_rows, train_end = connection.execute(f"""
                SELECT COUNT(*), MAX(timestamp) FROM {quote_identifier(train)}
            """).fetchall()[0]
            if (
                train_rows != config["dataset"]["expected_rows"]["train"]
                or train_rows != candidate["training_rows"]
                or train_end != candidate["train_max_timestamp"]
            ):
                raise ValueError(
                    "Training boundary or count differs from the candidate run."
                )
            catalog = np.asarray(
                connection.execute(f"""
                SELECT DISTINCT movieId FROM {quote_identifier(train)} ORDER BY movieId
            """).fetchnumpy()["movieId"]
            )
            history = grouped_history(
                connection.execute(f"""
                SELECT t.userId, t.movieId, ARG_MAX(t.liked, t.timestamp) AS liked
                FROM {quote_identifier(train)} t
                JOIN (SELECT DISTINCT userId FROM candidate_input) q USING (userId)
                GROUP BY t.userId, t.movieId ORDER BY t.userId, t.movieId
            """).fetchnumpy()
            )
            register_source(connection, root, manifest, "validation")
            validation = register_sample(connection, "validation", percentage, seed)
            validation_rows, validation_min = connection.execute(f"""
                SELECT COUNT(*), MIN(timestamp) FROM {quote_identifier(validation)}
            """).fetchall()[0]
            if (
                validation_rows != audit["partitions"]["validation"]["sample_rows"]
                or validation_min is None
                or train_end >= validation_min
            ):
                raise ValueError(
                    "Validation cohort differs from the audit or training boundary."
                )
            truth = grouped_history(
                connection.execute(f"""
                SELECT userId, movieId, ARG_MAX(liked, timestamp) AS liked
                FROM {quote_identifier(validation)}
                GROUP BY userId, movieId ORDER BY userId, movieId
            """).fetchnumpy()
            )
            results, paired = evaluate_catalog(
                context,
                grouped,
                catalog,
                history,
                truth,
                cutoffs,
                budget,
                repetitions,
                seed,
            )
        verify_retrieval_metrics(
            {
                **results[RETRIEVAL],
                "metrics": {str(budget): results[RETRIEVAL]["metrics"][str(budget)]},
            },
            candidate["retrieval_metrics"],
            budget,
        )
        path = stage / "ranked_candidates.parquet"
        export_columns = export_scores(path, context, scores, grouped)
        report = {
            "status": "passed",
            "task": "catalog_reranking",
            "evaluation_partition": "validation",
            "test_evaluated": False,
            "models_refit": False,
            "selection_scope": "frozen validation-selected models; exploratory catalog evaluation",
            "evaluation_scope": "full-training-known catalog, retrieved pool of up to 200 movies",
            "relevance_scope": "observed novel liked interactions, unobserved items have zero credit",
            "ndcg_denominator": "all training-catalog reachable novel positives per user",
            "sample_percentage": percentage,
            **metadata,
            **provenance,
            "candidate_manifest_sha256": candidate_hash,
            "candidate_feature_artifact_sha256": candidate["candidate_artifact_sha256"],
            "retrieval_selection_sha256": candidate["retrieval_selection_sha256"],
            "retrieval_policy": POLICY,
            "ranking_policy": FUSION,
            "query_timestamp": candidate["query_timestamp"],
            "candidate_budget": budget,
            "candidate_rows": rows,
            "query_users": candidate["query_users"],
            "training_catalog_movies": len(catalog),
            "cutoffs": list(cutoffs),
            "full_budget_recall_reproduced": True,
            "methods": results,
            "paired_ndcg_at_10_vs_retrieval": paired,
            "artifact": path.name,
            "artifact_sha256": digest(path),
            "artifact_size_bytes": path.stat().st_size,
            "artifact_columns": export_columns,
            "targets_in_scored_artifact": [],
            "artifact_directory": str(destination),
            "elapsed_seconds": round(perf_counter() - started, 4),
            "process_peak_memory_mib": round(peak_memory_mib(), 4),
        }
        write_report(report, stage / "manifest.json")
        stage.rename(destination)
    write_report(report, report_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-percentage", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=2000)
    args = parser.parse_args()
    report = run(args.sample_percentage, args.repetitions)
    for cutoff in report["cutoffs"]:
        print(f"\nCATALOG RERANKING @ {cutoff}")
        print(
            f"{'Method':36s} {'NDCG known':>12s} {'Recall known':>13s} {'Recall all':>12s}"
        )
        for name, method in report["methods"].items():
            metrics = method["metrics"][str(cutoff)]
            print(
                f"{name:36s} {metrics['ndcg_known_macro']:12.5f} "
                f"{metrics['recall_known_macro']:13.5f} "
                f"{metrics['recall_all_novel_macro']:12.5f}"
            )
    print("\nPAIRED NDCG@10: candidate minus retrieval order")
    for name, paired in report["paired_ndcg_at_10_vs_retrieval"].items():
        print(
            f"{name:36s} {paired['delta']:+.5f} "
            f"[{paired['ci95_lower']:+.5f}, {paired['ci95_upper']:+.5f}]"
        )
    keys = (
        "status",
        "sample_percentage",
        "selection_sample_percentage",
        "query_users",
        "candidate_rows",
        "full_budget_recall_reproduced",
        "elapsed_seconds",
        "process_peak_memory_mib",
        "artifact_directory",
    )
    print(json.dumps({key: report[key] for key in keys}, indent=2))


if __name__ == "__main__":
    main()
