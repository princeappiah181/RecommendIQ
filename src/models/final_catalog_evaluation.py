"""Evaluate the locked retrieval-aware ranker on the full temporal holdout.

A validation-only smoke run is mandatory before accessing test labels or users.
The final evaluation builds bounded candidate batches using training-only
snapshots and writes label-free scored shards before loading any test truth.
"""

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
from src.features.history import load_feature_config
from src.features.resources import (
    configure_feature_connection,
    ensure_disk_capacity,
    peak_memory_mib,
)
from src.models.baselines import matching_audit
from src.models.candidate_features import (
    CANDIDATE_SCHEMA,
    KEY_COLUMNS,
    POLICY,
    build_query_features,
    columns,
    generate_candidates,
    load_selection,
    prepare_snapshots,
    register_candidate_requests,
    require_same_keys,
    validate_feature_rows,
    verify_retrieval_metrics,
)
from src.models.catalog_reranking import (
    RETRIEVAL,
    binary_ndcg,
    checked_vector,
    load_candidate_manifest,
    require_fields,
)
from src.models.collaborative_retrieval import (
    CollaborativeGenerator,
    digest,
    fit_or_load,
    load_collaborative_config,
)
from src.models.compare_ranking import (
    read_json,
    safe_name,
    trusted_bundle,
    verify_validation_source,
)
from src.models.dataset import (
    FEATURE_COLUMNS,
    INTERACTION_SCHEMA,
    load_feature_manifest,
    load_model_config,
    quote_identifier,
    register_sample,
    register_source,
)
from src.models.hybrid_retrieval import HybridGenerator, load_hybrid_config
from src.models.prepare import write_report
from src.models.retrieval import (
    CandidateGenerator,
    grouped_history,
    load_catalog,
    load_retrieval_config,
)
from src.models.train_ranking import load_ranking_config
from src.utils.config import resolve_path

SELECTED = "retrieval_ranker_all_users_a25"
RANKER = "xgboost_ranker"
BUDGET = 200
CUTOFFS = (5, 10, 20)
REPETITIONS = 2000
SHARD_COLUMNS = (
    "userId",
    "movieId",
    "timestamp",
    "retrieval_rank",
    "user_is_cold",
    "ranker_score",
    "final_score",
    "recommendation_rank",
)


def verify_frozen_selection(reports, metadata):
    """Require the committed validation selection and its exact supporting report."""
    path = reports / "recommendation_selection.json"
    selection = read_json(path)
    require_fields(
        selection,
        {
            "status": "selected_on_validation",
            "task": "end_to_end_recommendation",
            "selected_policy": SELECTED,
            "retrieval_policy": POLICY,
            "ranking_signal": RANKER,
            "retrieval_weight": 0.75,
            "ranker_weight": 0.25,
            "routing": "all_users",
            "normalization": "per_user_percentile",
            "candidate_budget": BUDGET,
            "selection_metric": "ndcg_known_macro@10",
            "sample_percentage": 10,
            "feature_manifest_sha256": metadata["feature_manifest_sha256"],
            "dataset_audit_sha256": metadata["dataset_audit_sha256"],
            "test_evaluated": False,
        },
        "Frozen recommendation selection",
    )
    report_path = reports / "retrieval_aware_reranking_010pct.json"
    if digest(report_path) != selection["selection_report_sha256"]:
        raise ValueError("Recommendation selection evidence checksum differs.")
    source = read_json(report_path)
    require_fields(
        source,
        {
            "status": "passed",
            "task": "retrieval_aware_reranking",
            "sample_percentage": 10,
            "evaluation_partition": "validation",
            "selection_eligible": True,
            "test_evaluated": False,
            "models_refit": False,
            "prior_methods_reproduced": True,
            "full_budget_recall_reproduced": True,
            "candidate_budget": BUDGET,
            "feature_manifest_sha256": metadata["feature_manifest_sha256"],
            "dataset_audit_sha256": metadata["dataset_audit_sha256"],
            "seed": metadata["seed"],
            "retrieval_selection_sha256": selection["retrieval_selection_sha256"],
            "ranking_selection_sha256": selection["ranking_selection_sha256"],
        },
        "Recommendation validation evidence",
    )
    decision = source["validation_decision"]
    require_fields(
        decision,
        {
            "screen_winner": SELECTED,
            "recommended_policy": SELECTED,
            "confirmation_bootstrap": selection["confirmation_bootstrap"],
        },
        "Recommendation decision",
    )
    require_fields(
        source["policy_definitions"][SELECTED],
        {
            "signal": RANKER,
            "alpha": 0.25,
            "route": "all_users",
        },
        "Recommendation weights",
    )
    if (
        decision["confirmation_bootstrap"]["ci95_lower"] <= 0
        or decision["policy_summaries"][SELECTED]["confirm_recall_delta"] < -1e-12
        or source["metrics"][SELECTED] != selection["validation_metrics"]
        or source["metrics"][RETRIEVAL] != selection["baseline_metrics"]
    ):
        raise ValueError(
            "Frozen policy does not meet its validation selection criteria."
        )
    for name in ("retrieval", "ranking"):
        if (
            digest(reports / f"{name}_selection.json")
            != selection[f"{name}_selection_sha256"]
        ):
            raise ValueError(
                f"{name} selection changed after recommendation was frozen."
            )
    return selection, source, digest(path)


def load_frozen_ranker(reports, metadata, selection):
    """Load only the selected ranker's trusted local artifact, never train it."""
    rank_path = reports / "ranking_selection.json"
    rank = read_json(rank_path)
    require_fields(
        rank,
        {
            "status": "selected_on_validation",
            "task": "ranking",
            "sample_percentage": 10,
            "feature_manifest_sha256": metadata["feature_manifest_sha256"],
            "dataset_audit_sha256": metadata["dataset_audit_sha256"],
            "test_evaluated": False,
        },
        "Ranking selection",
    )
    if digest(rank_path) != selection["ranking_selection_sha256"]:
        raise ValueError("Ranking selection checksum differs.")
    if (
        digest(reports / "ranking_comparison_010pct.json")
        != rank["comparison_report_sha256"]
    ):
        raise ValueError("Ranking comparison evidence changed.")
    ranking = load_ranking_config()
    directory = resolve_path(ranking["artifacts"]["directory"]) / safe_name(
        rank["ranking_run"]
    )
    manifest_path = directory / "manifest.json"
    if digest(manifest_path) != rank["ranking_manifest_sha256"]:
        raise ValueError("Selected ranker manifest checksum differs.")
    manifest = read_json(manifest_path)
    verify_validation_source(manifest, metadata)
    require_fields(
        manifest,
        {
            "task": "ranking",
            "feature_columns": list(FEATURE_COLUMNS),
        },
        "Ranker manifest",
    )
    info = manifest["models"][RANKER]
    if info["artifact_sha256"] != rank["ranker_artifact_sha256"][RANKER]:
        raise ValueError("Selected ranker artifact checksum differs.")
    bundle = trusted_bundle(directory, RANKER, info, "ranking", FEATURE_COLUMNS)
    return bundle["estimator"], {
        "ranker_artifact_sha256": info["artifact_sha256"],
        "ranker_manifest_sha256": digest(manifest_path),
    }


def load_batch_matrix(connection, rows):
    """Read only label-free query metadata and the 64 float32 model predictors."""
    projection = ", ".join(
        f"CAST({quote_identifier(name)} AS FLOAT) AS {quote_identifier(name)}"
        for name in FEATURE_COLUMNS
    )
    values = connection.execute(f"""
        SELECT userId, movieId, timestamp, retrieval_rank,
               user_is_cold AS cold_flag,
               {projection}
        FROM final_candidate_output
        ORDER BY userId, movieId, timestamp
    """).fetchnumpy()
    matrix = np.empty((rows, len(FEATURE_COLUMNS)), dtype=np.float32)
    for index, name in enumerate(FEATURE_COLUMNS):
        matrix[:, index] = checked_vector(values.pop(name), rows, name, np.float32)
    context = {name: checked_vector(v, rows, name) for name, v in values.items()}
    return matrix, context


def score_frozen_policy(context, ranker_scores, timestamp, budget=BUDGET):
    """Rank every queried user's exact retrieval pool with the locked 75/25 blend."""
    users = np.asarray(context["userId"])
    movies = np.asarray(context["movieId"])
    ranks = np.asarray(context["retrieval_rank"])
    times = np.asarray(context["timestamp"])
    cold = np.asarray(context["cold_flag"])
    if (
        users.ndim != 1
        or not len(users)
        or any(x.shape != users.shape for x in (movies, ranks, times, cold))
        or any(
            not np.issubdtype(x.dtype, np.integer)
            for x in (users, movies, ranks, times, cold)
        )
        or np.any(users <= 0)
        or np.any(movies <= 0)
        or np.any(users[1:] < users[:-1])
        or np.any((users[1:] == users[:-1]) & (movies[1:] <= movies[:-1]))
        or np.any(times != timestamp)
        or not np.isin(cold, (0, 1)).all()
    ):
        raise ValueError("Invalid frozen candidate metadata.")
    _, starts, sizes = np.unique(users, return_index=True, return_counts=True)
    for start, size in zip(starts, sizes, strict=True):
        end = start + size
        if (
            not 1 <= size <= budget
            or not np.array_equal(np.sort(ranks[start:end]), np.arange(1, size + 1))
            or np.any(cold[start:end] != cold[start])
        ):
            raise ValueError("Candidate retrieval ranks or cold-user cohort differ.")
    raw = checked_vector(ranker_scores, len(users), "ranker_score", np.float64)
    prior = per_user_percentile(users, -ranks.astype(np.float64))
    ranker = per_user_percentile(users, raw)
    blend = 0.75 * prior + 0.25 * ranker
    order = np.lexsort((movies, -blend, users))
    recommendation_ranks = (
        np.arange(len(order)) - np.repeat(starts, sizes) + 1
    ).astype(np.int32)
    return order, recommendation_ranks, blend


def write_shard(path, context, raw, timestamp, budget=BUDGET):
    order, ranks, blend = score_frozen_policy(context, raw, timestamp, budget)
    table = pa.table(
        {
            "userId": context["userId"][order].astype(np.int32),
            "movieId": context["movieId"][order].astype(np.int32),
            "timestamp": context["timestamp"][order].astype(np.int64),
            "retrieval_rank": context["retrieval_rank"][order].astype(np.int32),
            "user_is_cold": context["cold_flag"][order].astype(np.uint8),
            "ranker_score": raw[order].astype(np.float64),
            "final_score": blend[order],
            "recommendation_rank": ranks,
        }
    )
    pq.write_table(table, path, compression="zstd")
    file = pq.ParquetFile(path)
    if file.metadata.num_rows != len(order) or file.schema_arrow != table.schema:
        raise ValueError("Scored shard does not match exported schema or row count.")
    return {
        "file": path.name,
        "rows": len(order),
        "users": len(np.unique(context["userId"])),
        "sha256": digest(path),
        "size_bytes": path.stat().st_size,
    }


def read_shard(directory, entry):
    path = directory / entry["file"]
    if digest(path) != entry["sha256"] or path.stat().st_size != entry["size_bytes"]:
        raise ValueError("Scored shard checksum or size differs.")
    table = pq.read_table(path)
    if tuple(table.column_names) != SHARD_COLUMNS or table.num_rows != entry["rows"]:
        raise ValueError("Scored shard inventory or schema differs.")
    if any(table[name].null_count for name in SHARD_COLUMNS):
        raise ValueError("Scored shard contains nulls.")
    return {
        name: checked_vector(
            table[name].combine_chunks().to_numpy(zero_copy_only=False),
            entry["rows"],
            name,
        )
        for name in SHARD_COLUMNS
    }


def cleanup_batch(connection):
    """Drop only transient candidate relations, retaining all training snapshots."""
    # Remove dependent views before their source relations. Consume DDL results.
    for name in (
        "candidate_affinity_view",
        "validation_content_features",
        "validation_genre_history",
        "validation_history_features",
        "validation_split",
        "candidate_keys",
    ):
        connection.execute(f"DROP VIEW IF EXISTS {quote_identifier(name)}").fetchall()
    for name in (
        "final_candidate_output",
        "final_candidate_predictors",
        "candidate_context",
        "candidate_requests",
    ):
        connection.execute(f"DROP TABLE IF EXISTS {quote_identifier(name)}").fetchall()


def build_and_score_batch(
    connection,
    generator,
    users,
    history,
    timestamp,
    feature_config,
    ranker,
    threads,
    path,
):
    ranks, personalized = generate_candidates(
        generator, users, history, BUDGET, threads
    )
    rows = register_candidate_requests(connection, ranks, timestamp)
    try:
        build_query_features(
            connection, "candidate_keys", "final_candidate_predictors", feature_config
        )
        connection.execute(f"""
            CREATE TEMP TABLE final_candidate_output AS
            SELECT {columns(KEY_COLUMNS, "p")}, r.retrieval_rank,
                   {columns(FEATURE_COLUMNS, "p")}
            FROM final_candidate_predictors p
            JOIN candidate_requests r USING (userId, movieId, timestamp)
        """)
        validate_feature_rows(
            connection, "final_candidate_output", CANDIDATE_SCHEMA, rows
        )
        require_same_keys(connection, "candidate_requests", "final_candidate_output")
        cold_movies, future = connection.execute("""
            SELECT COUNT(*) FILTER (WHERE movie_is_cold != 0),
                   COUNT(*) FILTER (WHERE movie_release_in_future = 1)
            FROM final_candidate_output
        """).fetchall()[0]
        if cold_movies:
            raise ValueError(
                "Retrieved movies must belong to the training-known catalog."
            )
        matrix, context = load_batch_matrix(connection, rows)
        with threadpool_limits(limits=threads):
            raw = checked_vector(
                ranker.predict(matrix), rows, "ranker_score", np.float64
            )
        del matrix
        entry = write_shard(path, context, raw, timestamp)
        if entry["users"] != len(users):
            raise ValueError("Candidate batch lost query users.")
        entry["personalized_users"] = personalized
        entry["future_release_metadata_rows"] = int(future)
        return entry
    finally:
        cleanup_batch(connection)


def evaluate_shards(
    directory, inventory, catalog, history, truth, users, timestamp, seed
):
    """Measure the frozen policy and original retrieval on all identical pools."""
    methods = (RETRIEVAL, SELECTED)
    accum = {
        name: RetrievalAccumulator((*CUTOFFS, BUDGET), catalog) for name in methods
    }
    vectors = {name: {k: [] for k in CUTOFFS} for name in methods}
    recall10 = {name: [] for name in methods}
    oracle = {k: [] for k in CUTOFFS}
    warm_flags = []
    catalog_set = set(map(int, catalog))
    empty = np.array([], dtype=catalog.dtype)
    inspected = []
    total_rows = 0
    for entry in inventory:
        data = read_shard(directory, entry)
        shard_users = data["userId"]
        unique, starts, sizes = np.unique(
            shard_users, return_index=True, return_counts=True
        )
        if (
            np.any(shard_users[1:] < shard_users[:-1])
            or np.any(data["timestamp"] != timestamp)
            or len(unique) != entry["users"]
            or np.any((sizes < 1) | (sizes > BUDGET))
        ):
            raise ValueError("Scored shard query metadata differs.")
        # Independently reconstruct the frozen score and order from persisted ranker scores.
        order = np.lexsort((data["movieId"], shard_users))
        context = {
            "userId": shard_users[order],
            "movieId": data["movieId"][order],
            "timestamp": data["timestamp"][order],
            "retrieval_rank": data["retrieval_rank"][order],
            "cold_flag": data["user_is_cold"][order],
        }
        verified, ranks, blend = score_frozen_policy(
            context, data["ranker_score"][order], timestamp
        )
        if (
            not np.array_equal(order[verified], np.arange(entry["rows"]))
            or not np.array_equal(data["recommendation_rank"], ranks)
            or not np.allclose(
                data["final_score"], blend[verified], atol=1e-12, rtol=0.0
            )
        ):
            raise ValueError(
                "Persisted final rank or score differs from the locked policy."
            )

        for uid, start, size in zip(unique, starts, sizes, strict=True):
            user = int(uid)
            end = start + size
            inspected.append(user)
            total_rows += int(size)
            seen = set(map(int, history.get(user, (empty, empty))[0]))
            cold = not seen
            if np.any(data["user_is_cold"][start:end] != int(cold)):
                raise ValueError(
                    "Candidate cold-user flags differ from training history."
                )
            movies, labels = truth[user]
            novel = set(map(int, movies[labels == 1])) - seen
            known = novel & catalog_set
            final_items = data["movieId"][start:end]
            original_items = final_items[np.argsort(data["retrieval_rank"][start:end])]
            if len(final_items) != min(BUDGET, len(catalog_set) - len(seen)):
                raise ValueError(
                    "Candidate count differs from the fixed retrieval budget."
                )
            if known:
                warm_flags.append(not cold)
                available = sorted(known.intersection(final_items))
                for k in CUTOFFS:
                    oracle[k].append(binary_ndcg(available, known, k))
            for name, items in ((RETRIEVAL, original_items), (SELECTED, final_items)):
                accum[name].update(items, known, novel, seen=seen, cold=cold)
                if known:
                    for k in CUTOFFS:
                        vectors[name][k].append(binary_ndcg(items, known, k))
                    recall10[name].append(
                        len(known.intersection(items[:10])) / len(known)
                    )

    if inspected != list(users) or set(inspected) != set(truth):
        raise ValueError("Scored evaluation omitted or duplicated query users.")
    if total_rows != sum(entry["rows"] for entry in inventory):
        raise ValueError("Final scored row count differs from shard inventory.")
    warm = np.asarray(warm_flags, dtype=bool)
    if len(warm) < 2:
        raise ValueError("Insufficient known-positive eligible users.")

    def mean(values):
        return float(np.mean(values)) if len(values) else None

    results = {}
    for name, accumulator in accum.items():
        result = accumulator.report()
        for k in CUTOFFS:
            ndcg = np.asarray(vectors[name][k])
            result["metrics"][str(k)].update(
                {
                    "ndcg_known_macro": mean(ndcg),
                    "warm_ndcg_known_macro": mean(ndcg[warm]),
                    "cold_ndcg_known_macro": mean(ndcg[~warm]),
                    "retrieval_oracle_ndcg_known_macro": mean(oracle[k]),
                }
            )
        results[name] = result
    if (
        results[RETRIEVAL]["metrics"][str(BUDGET)]
        != results[SELECTED]["metrics"][str(BUDGET)]
    ):
        raise ValueError("Ranking changed full-budget candidate recall.")
    paired = {
        "ndcg@10": paired_ndcg_bootstrap(
            vectors[RETRIEVAL][10],
            vectors[SELECTED][10],
            repetitions=REPETITIONS,
            seed=seed,
        ),
        "recall_known_macro@10": paired_ndcg_bootstrap(
            recall10[RETRIEVAL],
            recall10[SELECTED],
            repetitions=REPETITIONS,
            seed=seed,
        ),
    }
    return results, paired


def verify_smoke_scores(directory, inventory, prior_path, prior_hash, timestamp):
    """Prove exact candidate key/rank parity and numerical ranker-score parity."""
    if digest(prior_path) != prior_hash:
        raise ValueError("Prior smoke scored artifact checksum differs.")
    prior = pq.read_table(
        prior_path,
        columns=[
            "userId",
            "movieId",
            "timestamp",
            "retrieval_rank",
            "user_is_cold",
            "ranker_score",
        ],
    )
    expected = {
        name: prior[name].combine_chunks().to_numpy(zero_copy_only=False)
        for name in prior.column_names
    }
    actual = {}
    for entry in inventory:
        data = read_shard(directory, entry)
        for name in (*expected, "recommendation_rank"):
            actual.setdefault(name, []).append(data[name])
    actual = {name: np.concatenate(items) for name, items in actual.items()}
    order_expected = np.lexsort((expected["movieId"], expected["userId"]))
    order_actual = np.lexsort((actual["movieId"], actual["userId"]))
    for key in ("userId", "movieId", "timestamp", "retrieval_rank", "user_is_cold"):
        if not np.array_equal(expected[key][order_expected], actual[key][order_actual]):
            raise ValueError(
                f"Validation smoke key or retrieval rank parity failed: {key}"
            )
    a = actual["ranker_score"][order_actual]
    b = expected["ranker_score"][order_expected]
    if not np.allclose(a, b, atol=1e-8, rtol=1e-6):
        raise ValueError("Validation smoke ranker score parity failed.")
    context = {
        name: expected[name][order_expected]
        for name in ("userId", "movieId", "timestamp", "retrieval_rank")
    }
    context["cold_flag"] = expected["user_is_cold"][order_expected]
    ranked, ranks, _ = score_frozen_policy(context, b, timestamp)
    prior_ranks = np.empty_like(ranks)
    prior_ranks[ranked] = ranks
    if not np.array_equal(actual["recommendation_rank"][order_actual], prior_ranks):
        raise ValueError("Validation smoke final ranking differs from saved scores.")
    return {
        "passed": True,
        "rows": len(a),
        "key_mismatches": 0,
        "rank_mismatches": 0,
        "maximum_ranker_absolute_difference": float(np.max(np.abs(a - b))),
    }


def verify_smoke_metrics(actual, expected):
    """Compare every previously recorded metric, allowing only rounding noise."""
    for name in (RETRIEVAL, SELECTED):
        lhs, rhs = actual[name], expected[name]
        for key, value in rhs.items():
            if key != "metrics" and lhs[key] != value:
                raise ValueError(f"Validation smoke cohort parity failed: {name}/{key}")
        for cutoff, metrics in rhs["metrics"].items():
            for metric, value in metrics.items():
                observed = lhs["metrics"][cutoff][metric]
                if value is None:
                    same = observed is None
                else:
                    same = np.isclose(observed, value, atol=1e-10, rtol=1e-9)
                if not same:
                    raise ValueError(
                        f"Validation smoke metric parity failed: {name}/{cutoff}/{metric}"
                    )


def verify_smoke_gate(reports, selection_hash, feature_hash):
    """No test source is opened until the exact locked policy passes a smoke run."""
    path = reports / "final_catalog_validation_smoke.json"
    report = read_json(path)
    require_fields(
        report,
        {
            "status": "passed",
            "evaluation_partition": "validation",
            "sample_percentage": 1,
            "test_evaluated": False,
            "models_refit": False,
            "recommendation_selection_sha256": selection_hash,
            "feature_manifest_sha256": feature_hash,
            "full_budget_recall_preserved": True,
            "selected_policy": SELECTED,
        },
        "Required validation smoke report",
    )
    if report["batch_count"] < 2:
        raise ValueError("Validation smoke must exercise multiple batches.")
    if report["validation_smoke_parity"]["passed"] is not True:
        raise ValueError("Validation smoke score/rank parity is not passed.")
    artifact_manifest = resolve_path(report["artifact_directory"]) / "manifest.json"
    if digest(artifact_manifest) != digest(path):
        raise ValueError("Validation smoke report differs from its artifact manifest.")
    return digest(path)


def run(partition: str, batch_users: int) -> dict[str, Any]:
    started = perf_counter()
    if partition not in ("validation", "test") or not 1 <= batch_users <= 1024:
        raise ValueError("Invalid evaluation partition or batch size (1–1024 users).")
    smoke = partition == "validation"
    config = load_model_config()
    seed = config["sampling"]["seed"]
    feature_root = resolve_path(config["dataset"]["run_directory"])
    feature_manifest = load_feature_manifest(
        feature_root, config["dataset"]["expected_rows"]
    )
    feature_hash = digest(feature_root / "manifest.json")
    reports = resolve_path(config["reports"]["directory"])
    audit_path, audit = matching_audit(reports, 10, seed, feature_hash)
    metadata = {
        "sample_percentage": 10,
        "seed": seed,
        "validation_rows": audit["partitions"]["validation"]["sample_rows"],
        "feature_manifest_sha256": feature_hash,
        "dataset_audit_sha256": digest(audit_path),
    }
    selection, selection_source, selection_hash = verify_frozen_selection(
        reports, metadata
    )
    validation_dir = resolve_path(
        "data/processed/features/candidates/validation_010pct"
    )
    validation_candidate, _, candidate_hash = load_candidate_manifest(
        validation_dir, reports, 10, metadata, audit
    )
    if candidate_hash != selection_source["candidate_manifest_sha256"]:
        raise ValueError(
            "Validation candidate manifest differs from frozen selection evidence."
        )
    smoke_hash = (
        None if smoke else verify_smoke_gate(reports, selection_hash, feature_hash)
    )
    retrieval = load_retrieval_config("configs/retrieval.yaml")
    hybrid = load_hybrid_config("configs/hybrid_retrieval.yaml")
    collaborative = load_collaborative_config("configs/collaborative.yaml")
    retrieval_path, retrieval_selection = load_selection(
        reports, feature_hash, retrieval, hybrid
    )
    if digest(retrieval_path) != selection["retrieval_selection_sha256"]:
        raise ValueError("Frozen retrieval selection differs.")
    ranker, ranker_provenance = load_frozen_ranker(reports, metadata, selection)
    feature_config = feature_manifest["feature_config"]
    current_config = load_feature_config()
    for section in ("history", "content", "genre_affinity"):
        if feature_config[section] != current_config[section]:
            raise ValueError(f"Feature semantics differ from full build: {section}")
    movie_path = resolve_path("data/processed/movielens/movies.parquet")
    if digest(movie_path) != validation_candidate["movie_metadata_sha256"]:
        raise ValueError("Movie metadata changed since validated candidate generation.")
    output_root = resolve_path("data/processed/features/final_catalog")
    output_root.mkdir(parents=True, exist_ok=True)
    suffix = "validation_smoke_001pct" if smoke else "test_full"
    destination = output_root / suffix
    report_path = reports / (
        "final_catalog_validation_smoke.json" if smoke else "final_catalog_test.json"
    )
    if destination.exists() or report_path.exists():
        raise FileExistsError(
            "Final evaluation run exists; do not overwrite its evidence."
        )
    optimization = current_config["optimization"]
    ensure_disk_capacity(
        output_root, optimization["resources"]["minimum_free_disk_gib"]
    )
    threads = config["resources"]["threads"]
    expected = config["dataset"]["expected_rows"]
    artifact_dir = resolve_path(retrieval_selection["artifact_directory"])
    configured_dir = (
        resolve_path(collaborative["artifacts"]["directory"])
        / collaborative["artifacts"]["run_name"]
    )
    if artifact_dir != configured_dir or not artifact_dir.is_dir():
        raise ValueError(
            "Verified full-training factors are required; refit is prohibited."
        )
    if (
        digest(artifact_dir / "manifest.json")
        != retrieval_selection["artifact_manifest_sha256"]
        or digest(artifact_dir / "factors.npz")
        != retrieval_selection["factor_artifact_sha256"]
    ):
        raise ValueError("Selected SVD factor artifact checksum differs.")

    smoke_reference = None
    smoke_candidate = None
    prior_path = None
    prior_hash = None
    if smoke:
        smoke_audit_path, smoke_audit = matching_audit(reports, 1, seed, feature_hash)
        smoke_metadata = {
            **metadata,
            "sample_percentage": 1,
            "dataset_audit_sha256": digest(smoke_audit_path),
        }
        smoke_candidate, _, smoke_candidate_hash = load_candidate_manifest(
            resolve_path("data/processed/features/candidates/validation_001pct"),
            reports,
            1,
            smoke_metadata,
            smoke_audit,
        )
        smoke_reference = read_json(reports / "retrieval_aware_reranking_001pct.json")
        require_fields(
            smoke_reference,
            {
                "status": "passed",
                "sample_percentage": 1,
                "test_evaluated": False,
                "candidate_manifest_sha256": smoke_candidate_hash,
                "feature_manifest_sha256": feature_hash,
                "dataset_audit_sha256": digest(smoke_audit_path),
                "retrieval_selection_sha256": selection["retrieval_selection_sha256"],
                "ranking_selection_sha256": selection["ranking_selection_sha256"],
                "prior_methods_reproduced": True,
                "full_budget_recall_reproduced": True,
            },
            "Validation smoke benchmark",
        )
        prior_dir = resolve_path(
            "data/processed/features/recommendations/validation_001pct"
        )
        prior_manifest = read_json(prior_dir / "manifest.json")
        if (
            digest(prior_dir / "manifest.json")
            != smoke_reference["scored_manifest_sha256"]
        ):
            raise ValueError("Prior validation score manifest changed.")
        prior_path = prior_dir / "ranked_candidates.parquet"
        prior_hash = smoke_reference["scored_artifact_sha256"]
        if (
            prior_manifest["artifact_sha256"] != prior_hash
            or digest(prior_path) != prior_hash
        ):
            raise ValueError("Prior validation score artifact changed.")

    with TemporaryDirectory(prefix=".final_catalog_", dir=output_root) as work:
        stage = Path(work) / "output"
        stage.mkdir()
        inventory = []
        with duckdb.connect() as connection:
            configure_feature_connection(connection, optimization)
            train = register_source(connection, feature_root, feature_manifest, "train")
            interaction_columns = tuple(name for name, _ in INTERACTION_SCHEMA)
            connection.execute(f"""
                CREATE TEMP VIEW train_split AS
                SELECT {columns(interaction_columns)} FROM {quote_identifier(train)}
            """)
            train_rows, train_end = connection.execute(
                "SELECT COUNT(*), MAX(timestamp) FROM train_split"
            ).fetchall()[0]
            if (
                train_rows != expected["train"]
                or train_end != validation_candidate["train_max_timestamp"]
            ):
                raise ValueError("Training data count or temporal boundary differs.")
            timestamp = int(train_end) + 1
            print(
                "Building training catalog and loading frozen SVD factors...",
                flush=True,
            )
            catalog = load_catalog(connection, train)
            factors, fit, loaded_dir, reused = fit_or_load(
                connection,
                train,
                catalog,
                collaborative,
                {
                    "feature_manifest_sha256": feature_hash,
                    "seed": seed,
                    "training_rows": train_rows,
                    "train_max_timestamp": train_end,
                    "training_catalog_movies": len(catalog.movie_ids),
                },
                threads,
            )
            if (
                not reused
                or loaded_dir != artifact_dir
                or fit["artifact_sha256"]
                != retrieval_selection["factor_artifact_sha256"]
            ):
                raise ValueError(
                    "Final evaluation must reuse unchanged training factors."
                )
            generator = HybridGenerator(
                CollaborativeGenerator(catalog, factors),
                CandidateGenerator(
                    catalog, retrieval["smoothing"], retrieval["content_weight"]
                ),
                hybrid,
            )
            connection.execute(f"""
                CREATE TEMP VIEW movies AS
                SELECT * FROM read_parquet({sql_literal(str(movie_path))})
            """)
            print(
                "Preparing frozen training history, content and genre snapshots...",
                flush=True,
            )
            prepare_snapshots(connection, feature_config)
            # Only now, after all policy/artifact checks, register the authorized
            # evaluation split. Query user identifiers, not observed test pairs.
            view = register_source(
                connection, feature_root, feature_manifest, partition
            )
            if smoke:
                view = register_sample(connection, "validation", 1, seed)
            connection.execute(f"""
                CREATE TEMP TABLE final_query_users AS
                SELECT DISTINCT userId FROM {quote_identifier(view)}
            """)
            users = [
                int(row[0])
                for row in connection.execute(
                    "SELECT userId FROM final_query_users ORDER BY userId"
                ).fetchall()
            ]
            if not users or any(user <= 0 for user in users):
                raise ValueError("Invalid or empty evaluation user cohort.")
            if smoke and len(users) != smoke_candidate["query_users"]:
                raise ValueError("Validation smoke user cohort differs.")
            if smoke and batch_users >= len(users):
                raise ValueError("Validation smoke must exercise multiple batches.")
            user_history = grouped_history(
                connection.execute("""
                SELECT t.userId, t.movieId, ARG_MAX(t.liked, t.timestamp) AS liked
                FROM train_split t JOIN final_query_users q ON t.userId = q.userId
                GROUP BY t.userId, t.movieId ORDER BY t.userId, t.movieId
            """).fetchnumpy()
            )
            print(
                f"Scoring {len(users):,} {partition} users in batches of {batch_users}...",
                flush=True,
            )
            for start in range(0, len(users), batch_users):
                batch = users[start : start + batch_users]
                number = len(inventory)
                entry = build_and_score_batch(
                    connection,
                    generator,
                    batch,
                    user_history,
                    timestamp,
                    feature_config,
                    ranker,
                    threads,
                    stage / f"scored_{number:05d}.parquet",
                )
                inventory.append(entry)
                print(
                    f"  Batch {number + 1}: {min(start + len(batch), len(users)):,}/{len(users):,} users; "
                    f"{entry['rows']:,} candidates",
                    flush=True,
                )

            # All candidate scores are now materialized. Only now load held-out outcomes.
            print(
                "All candidate scores sealed; reading observed evaluation positives...",
                flush=True,
            )
            observed_rows, first, last = connection.execute(f"""
                SELECT COUNT(*), MIN(timestamp), MAX(timestamp)
                FROM {quote_identifier(view)}
            """).fetchall()[0]
            if smoke:
                expected_rows = smoke_audit["partitions"]["validation"]["sample_rows"]
            else:
                expected_rows = expected["test"]
            split_boundary = feature_manifest["split_summary"][partition]
            if (
                observed_rows != expected_rows
                or first is None
                or last is None
                or first <= train_end
                or first < split_boundary["first_timestamp"]
                or last > split_boundary["last_timestamp"]
                or (
                    not smoke
                    and (
                        first != split_boundary["first_timestamp"]
                        or last != split_boundary["last_timestamp"]
                    )
                )
            ):
                raise ValueError(
                    "Held-out observation count or chronological boundary differs."
                )
            truth = grouped_history(
                connection.execute(f"""
                SELECT userId, movieId, ARG_MAX(liked, timestamp) AS liked
                FROM {quote_identifier(view)}
                GROUP BY userId, movieId ORDER BY userId, movieId
            """).fetchnumpy()
            )
        if sum(entry["users"] for entry in inventory) != len(users):
            raise ValueError("Scored batch user count differs from evaluation cohort.")
        results, paired = evaluate_shards(
            stage,
            inventory,
            catalog.movie_ids,
            user_history,
            truth,
            users,
            timestamp,
            seed,
        )
        parity = None
        if smoke:
            parity = verify_smoke_scores(
                stage, inventory, prior_path, prior_hash, timestamp
            )
            verify_smoke_metrics(results, smoke_reference["metrics"])
            verify_retrieval_metrics(
                {
                    **results[RETRIEVAL],
                    "metrics": {
                        str(BUDGET): results[RETRIEVAL]["metrics"][str(BUDGET)]
                    },
                },
                smoke_candidate["retrieval_metrics"],
                BUDGET,
            )
        report = {
            "status": "passed",
            "task": "frozen_end_to_end_catalog_evaluation",
            "evaluation_partition": partition,
            "sample_percentage": 1 if smoke else 100,
            "test_evaluated": not smoke,
            "models_refit": False,
            "validation_used_for_history": False,
            "seed": seed,
            "selected_policy": SELECTED,
            "retrieval_policy": POLICY,
            "retrieval_weight": 0.75,
            "ranker_weight": 0.25,
            "routing": "all_users",
            "normalization": "per_user_percentile",
            "training_rows": train_rows,
            "train_max_timestamp": train_end,
            "query_timestamp": timestamp,
            "query_timestamp_policy": "one_second_after_training_end",
            "evaluation_scope": "training-known catalog; full split query users except validation smoke",
            "evaluation_labels": "latest observed novel liked pairs; unobserved movies receive zero credit, not negative targets",
            "ndcg_denominator": "all reachable known novel positives per user",
            "evaluation_rows": observed_rows,
            "evaluation_first_timestamp": first,
            "evaluation_last_timestamp": last,
            "query_users": len(users),
            "training_catalog_movies": len(catalog.movie_ids),
            "candidate_budget": BUDGET,
            "candidate_rows": sum(entry["rows"] for entry in inventory),
            "personalized_query_users": sum(
                entry["personalized_users"] for entry in inventory
            ),
            "candidate_future_release_metadata_rows": sum(
                entry["future_release_metadata_rows"] for entry in inventory
            ),
            "batch_users": batch_users,
            "batch_count": len(inventory),
            "cutoffs": [*CUTOFFS, BUDGET],
            "full_budget_recall_preserved": True,
            "metrics": results,
            "paired_selected_minus_retrieval": paired,
            "feature_manifest_sha256": feature_hash,
            "recommendation_selection_sha256": selection_hash,
            "retrieval_selection_sha256": selection["retrieval_selection_sha256"],
            "ranking_selection_sha256": selection["ranking_selection_sha256"],
            "selection_report_sha256": selection["selection_report_sha256"],
            "validation_smoke_report_sha256": smoke_hash,
            "validation_smoke_parity": parity,
            "factor_artifact_sha256": retrieval_selection["factor_artifact_sha256"],
            "factor_manifest_sha256": retrieval_selection["artifact_manifest_sha256"],
            "movie_metadata_sha256": digest(movie_path),
            **ranker_provenance,
            "artifact_directory": str(destination),
            "artifact_columns": list(SHARD_COLUMNS),
            "artifact_shards": inventory,
            "targets_in_scored_artifact": [],
            "elapsed_seconds": round(perf_counter() - started, 4),
            "process_peak_memory_mib": round(peak_memory_mib(), 4),
        }
        write_report(report, stage / "manifest.json")
        stage.rename(destination)
    write_report(report, report_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--validation-smoke", action="store_true")
    modes.add_argument("--execute-final-test", action="store_true")
    parser.add_argument("--batch-users", type=int, default=512)
    args = parser.parse_args()
    report = run("validation" if args.validation_smoke else "test", args.batch_users)
    print(f"\nFROZEN {report['evaluation_partition'].upper()} CATALOG PERFORMANCE")
    for k in CUTOFFS:
        print(f"\n@{k}")
        print(
            f"{'Policy':36s} {'NDCG known':>12s} {'Recall known':>13s} {'Recall all':>12s}"
        )
        for name, result in report["metrics"].items():
            m = result["metrics"][str(k)]
            print(
                f"{name:36s} {m['ndcg_known_macro']:12.5f} "
                f"{m['recall_known_macro']:13.5f} {m['recall_all_novel_macro']:12.5f}"
            )
    keys = (
        "status",
        "evaluation_partition",
        "sample_percentage",
        "test_evaluated",
        "selected_policy",
        "evaluation_rows",
        "query_users",
        "candidate_rows",
        "batch_count",
        "full_budget_recall_preserved",
        "validation_smoke_parity",
        "paired_selected_minus_retrieval",
        "elapsed_seconds",
        "process_peak_memory_mib",
        "artifact_directory",
    )
    print(json.dumps({key: report[key] for key in keys}, indent=2))


if __name__ == "__main__":
    main()
