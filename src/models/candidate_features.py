"""Build label-free catalog candidate features from frozen training snapshots."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
from threadpoolctl import threadpool_limits

from src.data.ingest import sql_literal
from src.evaluation.retrieval_metrics import RetrievalAccumulator
from src.features.affinity import (
    build_affinity_features,
    build_evaluation_genre_history,
    build_frozen_genre_snapshot,
    build_movie_genre_bridge,
    validate_affinity_config,
)
from src.features.content import attach_content_features, build_movie_content
from src.features.history import (
    build_evaluation_history,
    build_frozen_snapshots,
    load_feature_config,
)
from src.features.resources import (
    configure_feature_connection,
    ensure_disk_capacity,
    peak_memory_mib,
)
from src.models.baselines import matching_audit
from src.models.collaborative_retrieval import (
    CollaborativeGenerator,
    digest,
    fit_or_load,
    load_collaborative_config,
)
from src.models.dataset import (
    FEATURE_COLUMNS,
    FEATURE_SCHEMA,
    INTERACTION_SCHEMA,
    load_feature_manifest,
    load_model_config,
    quote_identifier,
    register_sample,
    register_source,
    validate_sampling,
)
from src.models.hybrid_retrieval import HybridGenerator, load_hybrid_config
from src.models.prepare import write_report
from src.models.retrieval import (
    CandidateGenerator,
    grouped_history,
    load_catalog,
    load_retrieval_config,
)
from src.utils.config import resolve_path

KEY_SCHEMA = (
    ("userId", "INTEGER"),
    ("movieId", "INTEGER"),
    ("timestamp", "BIGINT"),
)
KEY_COLUMNS = tuple(name for name, _ in KEY_SCHEMA)
QUERY_FEATURE_SCHEMA = KEY_SCHEMA + FEATURE_SCHEMA
CANDIDATE_SCHEMA = KEY_SCHEMA + (("retrieval_rank", "INTEGER"),) + FEATURE_SCHEMA
POLICY = "rrf_dot_popularity_cosine"


def columns(names: tuple[str, ...], alias: str = "") -> str:
    """Quote the exact feature contract, optionally qualifying columns."""
    prefix = f"{quote_identifier(alias)}." if alias else ""
    return ", ".join(prefix + quote_identifier(name) for name in names)


def schema(connection, relation: str) -> tuple[tuple[str, str], ...]:
    return tuple(
        (row[0], row[1])
        for row in connection.execute(
            f"DESCRIBE SELECT * FROM {quote_identifier(relation)}"
        ).fetchall()
    )


def validate_keys(connection, relation: str) -> int:
    """Require nonempty positive IDs and unique interaction keys."""
    name = quote_identifier(relation)
    rows, distinct, invalid = connection.execute(f"""
        SELECT COUNT(*), COUNT(DISTINCT (userId, movieId, timestamp)),
               COUNT(*) FILTER (
                   WHERE userId IS NULL OR userId <= 0 OR movieId IS NULL
                   OR movieId <= 0 OR timestamp IS NULL
               )
        FROM {name}
    """).fetchall()[0]
    if rows == 0 or rows != distinct or invalid:
        raise ValueError(f"{relation}: empty, invalid or duplicate query keys.")
    return int(rows)


def validate_feature_rows(connection, relation: str, expected_schema, expected_rows):
    """Reject schema drift, missing rows, duplicate keys and nonfinite predictors."""
    if schema(connection, relation) != expected_schema:
        raise ValueError(f"{relation}: feature schema differs from the contract.")
    rows = validate_keys(connection, relation)
    if rows != expected_rows:
        raise ValueError(f"{relation}: feature row count differs from query count.")
    invalid = " OR ".join(
        f"{quote_identifier(name)} IS NULL OR "
        f"NOT isfinite(CAST({quote_identifier(name)} AS DOUBLE))"
        for name in FEATURE_COLUMNS
    )
    count = connection.execute(
        f"SELECT COUNT(*) FROM {quote_identifier(relation)} WHERE {invalid}"
    ).fetchall()[0][0]
    if count:
        raise ValueError(f"{relation}: null or nonfinite predictors.")
    return rows


def require_same_keys(connection, left: str, right: str) -> None:
    """Prove key conservation independently of total row counts."""
    a, b = quote_identifier(left), quote_identifier(right)
    for source, target in ((a, b), (b, a)):
        missing = connection.execute(f"""
            SELECT COUNT(*) FROM {source} x
            ANTI JOIN {target} y USING (userId, movieId, timestamp)
        """).fetchall()[0][0]
        if missing:
            raise ValueError("Feature query keys are not conserved.")


def prepare_snapshots(connection, config: dict[str, Any]) -> None:
    """Use the identical training-only snapshot builders as the full feature run."""
    validate_affinity_config(config["genre_affinity"])
    build_frozen_snapshots(connection, config["history"])
    build_movie_content(connection, config["content"])
    build_movie_genre_bridge(connection)
    build_frozen_genre_snapshot(connection, config["genre_affinity"])


def build_query_features(
    connection, requests: str, output: str, config: dict[str, Any]
) -> int:
    """Build 64 predictors from three keys; targets exist only as typed NULLs."""
    if schema(connection, requests) != KEY_SCHEMA:
        raise ValueError(
            "Query inputs must contain only userId, movieId and timestamp."
        )
    count = validate_keys(connection, requests)
    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW validation_split AS
        SELECT userId, movieId, CAST(NULL AS FLOAT) AS rating, timestamp,
               CAST(NULL AS UTINYINT) AS liked, CAST(NULL AS UTINYINT) AS relevance
        FROM {quote_identifier(requests)}
    """)
    build_evaluation_history(connection, "validation", config["history"])
    attach_content_features(connection, "validation", config["content"])
    # The affinity builder reads the historical/content context twice.
    connection.execute("""
        CREATE OR REPLACE TEMP TABLE candidate_context AS
        SELECT * FROM validation_content_features
    """)
    build_evaluation_genre_history(connection, "validation")
    build_affinity_features(
        connection,
        "validation",
        config["genre_affinity"],
        content_relation="candidate_context",
        output_relation="candidate_affinity_view",
    )
    output_name = quote_identifier(output)
    try:
        connection.execute(f"""
            CREATE TEMP TABLE {output_name} AS
            SELECT {columns(KEY_COLUMNS + FEATURE_COLUMNS)}
            FROM candidate_affinity_view
        """)
        validate_feature_rows(connection, output, QUERY_FEATURE_SCHEMA, count)
        require_same_keys(connection, requests, output)
    finally:
        connection.execute("DROP VIEW IF EXISTS candidate_affinity_view")
        connection.execute("DROP TABLE IF EXISTS candidate_context")
    return count


def verify_parity(
    connection, expected: str, actual: str, *, atol: float, rtol: float
) -> dict[str, Any]:
    """Validate every predictor against existing validation features, not labels."""
    if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError("Invalid parity tolerances.")
    count = validate_keys(connection, expected)
    validate_feature_rows(connection, expected, QUERY_FEATURE_SCHEMA, count)
    validate_feature_rows(connection, actual, QUERY_FEATURE_SCHEMA, count)
    require_same_keys(connection, expected, actual)
    aggregates = []
    for name, dtype in FEATURE_SCHEMA:
        feature = quote_identifier(name)
        a = f"a.{feature}"
        b = f"b.{feature}"
        difference = f"ABS(CAST({a} AS DOUBLE) - CAST({b} AS DOUBLE))"
        condition = (
            f"{difference} > {atol} + {rtol} * ABS(CAST({a} AS DOUBLE))"
            if dtype == "DOUBLE"
            else f"{a} != {b}"
        )
        aggregates.extend(
            [
                f"COUNT(*) FILTER (WHERE {condition})",
                f"MAX({difference})",
            ]
        )
    values = connection.execute(f"""
        SELECT {", ".join(aggregates)}
        FROM {quote_identifier(expected)} a
        JOIN {quote_identifier(actual)} b USING (userId, movieId, timestamp)
    """).fetchall()[0]
    features = {
        name: {
            "mismatches": int(values[2 * i]),
            "maximum_absolute_difference": float(values[2 * i + 1]),
        }
        for i, name in enumerate(FEATURE_COLUMNS)
    }
    mismatches = sum(item["mismatches"] for item in features.values())
    if mismatches:
        failed = [name for name, item in features.items() if item["mismatches"]]
        raise ValueError(f"Feature parity failed: {mismatches} mismatches in {failed}")
    cohorts = connection.execute(f"""
        SELECT user_is_cold, movie_is_cold, COUNT(*)
        FROM {quote_identifier(expected)}
        GROUP BY ALL ORDER BY 1, 2
    """).fetchall()
    return {
        "passed": True,
        "rows": count,
        "feature_count": len(FEATURE_COLUMNS),
        "absolute_tolerance": atol,
        "relative_tolerance": rtol,
        "feature_mismatches": mismatches,
        "maximum_absolute_difference": max(
            item["maximum_absolute_difference"] for item in features.values()
        ),
        "cohorts": {
            f"user_{'cold' if u else 'warm'}_movie_{'cold' if m else 'warm'}": n
            for u, m, n in cohorts
        },
        "features": features,
    }


def load_selection(reports, feature_hash, retrieval, hybrid):
    """Check the frozen retrieval policy and its exact selection evidence."""
    path = reports / "retrieval_selection.json"
    selection = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "status": "selected_on_validation",
        "task": "candidate_retrieval",
        "selected_policy": POLICY,
        "sample_percentage": 10,
        "candidate_budget": 200,
        "cold_user_policy": "popularity",
        "selection_metric": "recall_known_macro@200",
        "feature_manifest_sha256": feature_hash,
        "retrieval_settings": retrieval,
        "hybrid_settings": hybrid,
        "test_evaluated": False,
    }
    if any(selection.get(key) != value for key, value in required.items()):
        raise ValueError(
            "Frozen retrieval selection differs from the required contract."
        )
    files = {
        "dataset_audit_sha256": "dataset_audit_010pct.json",
        "baseline_report_sha256": "retrieval_baselines_010pct.json",
        "collaborative_report_sha256": "collaborative_retrieval_010pct.json",
        "hybrid_report_sha256": "hybrid_retrieval_010pct.json",
    }
    for key, filename in files.items():
        if digest(reports / filename) != selection[key]:
            raise ValueError(f"Selection evidence checksum differs: {filename}")
    return path, selection


def generate_candidates(generator, users, history, budget, threads):
    """Return deterministic label-free movie rankings for each requested user."""
    empty = np.array([], dtype=generator.catalog.movie_ids.dtype)
    known = set(map(int, generator.catalog.movie_ids))
    ranks = {}
    personalized_users = 0
    with threadpool_limits(limits=threads):
        for user in users:
            seen, liked = history.get(user, (empty, empty))
            predictions, personalized = generator.recommend(
                user, seen, seen[liked == 1], budget
            )
            items = np.asarray(predictions[POLICY], dtype=np.int32)
            expected = min(budget, len(known) - len(seen))
            if (
                len(items) != expected
                or not len(items)
                or len(set(map(int, items))) != len(items)
                or not set(map(int, items)) <= known
                or set(map(int, items)) & set(map(int, seen))
            ):
                raise ValueError(f"Invalid retrieved candidates for user {user}.")
            ranks[user] = items
            personalized_users += int(personalized)
    return ranks, personalized_users


def register_candidate_requests(connection, ranks, query_timestamp):
    """Store retrieval rank as metadata; never as a model predictor."""
    if not ranks:
        raise ValueError("No candidate requests.")
    arrays = {
        "userId": np.repeat(
            np.array(list(ranks), dtype=np.int32),
            [len(items) for items in ranks.values()],
        ),
        "movieId": np.concatenate(list(ranks.values())).astype(np.int32),
        "retrieval_rank": np.concatenate(
            [np.arange(1, len(items) + 1, dtype=np.int32) for items in ranks.values()]
        ),
    }
    connection.register("candidate_arrays", pa.table(arrays))
    try:
        connection.execute(f"""
            CREATE TEMP TABLE candidate_requests AS
            SELECT userId, movieId, CAST({int(query_timestamp)} AS BIGINT) AS timestamp,
                   retrieval_rank
            FROM candidate_arrays
        """)
    finally:
        connection.unregister("candidate_arrays")
    connection.execute("""
        CREATE TEMP VIEW candidate_keys AS
        SELECT userId, movieId, timestamp FROM candidate_requests
    """)
    return validate_keys(connection, "candidate_keys")


def retrieval_audit(connection, validation, ranks, history, catalog, budget):
    """Only after generation: compare the fixed candidate lists to observed positives."""
    truth = grouped_history(
        connection.execute(f"""
        SELECT userId, movieId, ARG_MAX(liked, timestamp) AS liked
        FROM {quote_identifier(validation)}
        GROUP BY userId, movieId ORDER BY userId, movieId
    """).fetchnumpy()
    )
    if list(truth) != list(ranks):
        raise ValueError("Retrieved query users differ from validation cohort.")
    metric = RetrievalAccumulator((budget,), catalog.movie_ids)
    empty = np.array([], dtype=catalog.movie_ids.dtype)
    known = set(map(int, catalog.movie_ids))
    for user, (movies, labels) in truth.items():
        seen = set(map(int, history.get(user, (empty, empty))[0]))
        novel = set(map(int, movies[labels == 1])) - seen
        metric.update(ranks[user], novel & known, novel, seen=seen, cold=not seen)
    return metric.report()


def verify_retrieval_metrics(actual, expected, budget):
    """Compare exact cohort counts and cutoff metrics to the original benchmark."""
    comparable = {
        **expected,
        "metrics": {str(budget): expected["metrics"][str(budget)]},
    }
    if actual != comparable:
        raise ValueError("Selected retrieval metrics could not be reproduced.")


def run(percentage: int) -> dict[str, Any]:
    started = perf_counter()
    config = load_model_config()
    seed = config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    root = resolve_path(config["dataset"]["run_directory"])
    manifest = load_feature_manifest(root, config["dataset"]["expected_rows"])
    feature_hash = digest(root / "manifest.json")
    reports = resolve_path(config["reports"]["directory"])
    audit_path, audit = matching_audit(reports, percentage, seed, feature_hash)
    retrieval = load_retrieval_config("configs/retrieval.yaml")
    hybrid = load_hybrid_config("configs/hybrid_retrieval.yaml")
    collaborative = load_collaborative_config("configs/collaborative.yaml")
    selection_path, selection = load_selection(reports, feature_hash, retrieval, hybrid)
    budget = selection["candidate_budget"]
    reference_path = reports / f"hybrid_retrieval_{percentage:03d}pct.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    reference_contract = {
        "status": "passed",
        "sample_percentage": percentage,
        "seed": seed,
        "feature_manifest_sha256": feature_hash,
        "dataset_audit_sha256": digest(audit_path),
        "artifact_manifest_sha256": selection["artifact_manifest_sha256"],
        "factor_artifact_sha256": selection["factor_artifact_sha256"],
        "retrieval_settings": retrieval,
        "hybrid_settings": hybrid,
        "test_evaluated": False,
    }
    if any(reference.get(key) != value for key, value in reference_contract.items()):
        raise ValueError(
            "Hybrid retrieval benchmark differs from the requested cohort."
        )
    if (
        percentage == 10
        and reference["methods"][POLICY] != selection["validation_metrics"]
    ):
        raise ValueError("Frozen selection metrics differ from the benchmark.")

    feature_config = manifest["feature_config"]
    current_config = load_feature_config()
    for section in ("history", "content", "genre_affinity"):
        if feature_config[section] != current_config[section]:
            raise ValueError(f"Feature semantics changed after full build: {section}")
    movie_path = resolve_path("data/processed/movielens/movies.parquet")
    if not movie_path.is_file():
        raise FileNotFoundError(movie_path)
    output_root = resolve_path("data/processed/features/candidates")
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / f"validation_{percentage:03d}pct"
    report_path = reports / f"candidate_features_{percentage:03d}pct.json"
    if destination.exists() or report_path.exists():
        raise FileExistsError(
            "Candidate run already exists; preserve or move it first."
        )
    optimization = current_config["optimization"]
    ensure_disk_capacity(
        output_root, optimization["resources"]["minimum_free_disk_gib"]
    )
    threads = config["resources"]["threads"]
    expected = audit["partitions"]["validation"]
    artifact_dir = resolve_path(selection["artifact_directory"])
    configured_dir = (
        resolve_path(collaborative["artifacts"]["directory"])
        / collaborative["artifacts"]["run_name"]
    )
    if artifact_dir != configured_dir or not artifact_dir.is_dir():
        raise ValueError("Selected collaborative artifact directory is unavailable.")
    if (
        digest(artifact_dir / "manifest.json") != selection["artifact_manifest_sha256"]
        or digest(artifact_dir / "factors.npz") != selection["factor_artifact_sha256"]
    ):
        raise ValueError("Selected collaborative artifact checksum differs.")

    with TemporaryDirectory(prefix=".candidate_build_", dir=output_root) as work:
        stage = Path(work) / "output"
        stage.mkdir()
        with duckdb.connect() as connection:
            configure_feature_connection(connection, optimization)
            train = register_source(connection, root, manifest, "train")
            register_source(connection, root, manifest, "validation")
            validation = register_sample(connection, "validation", percentage, seed)
            interaction_columns = tuple(name for name, _ in INTERACTION_SCHEMA)
            connection.execute(f"""
                CREATE TEMP VIEW train_split AS
                SELECT {columns(interaction_columns)} FROM {quote_identifier(train)}
            """)
            train_rows, train_max = connection.execute(
                "SELECT COUNT(*), MAX(timestamp) FROM train_split"
            ).fetchall()[0]
            validation_rows, validation_min = connection.execute(f"""
                SELECT COUNT(*), MIN(timestamp) FROM {quote_identifier(validation)}
            """).fetchall()[0]
            if (
                train_rows != config["dataset"]["expected_rows"]["train"]
                or validation_rows != expected["sample_rows"]
                or train_max is None
                or validation_min is None
                or train_max >= validation_min
            ):
                raise ValueError("Training/validation counts or time boundary differ.")
            query_timestamp = int(train_max) + 1
            connection.execute(
                f"CREATE OR REPLACE TEMP VIEW movies AS "
                f"SELECT * FROM read_parquet({sql_literal(str(movie_path))})"
            )
            print("Building training catalog and reusing frozen factors...", flush=True)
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
                    "train_max_timestamp": train_max,
                    "training_catalog_movies": len(catalog.movie_ids),
                },
                threads,
            )
            if (
                not reused
                or loaded_dir != artifact_dir
                or fit["artifact_sha256"] != selection["factor_artifact_sha256"]
            ):
                raise ValueError("Candidate generation must reuse selected factors.")
            # Only validation user IDs are supplied to the retrieval stage.
            connection.execute(f"""
                CREATE TEMP TABLE candidate_users AS
                SELECT DISTINCT userId FROM {quote_identifier(validation)}
            """)
            users = [
                int(row[0])
                for row in connection.execute(
                    "SELECT userId FROM candidate_users ORDER BY userId"
                ).fetchall()
            ]
            if len(users) != expected["sample_users"]:
                raise ValueError("Validation query cohort differs from audit.")
            history = grouped_history(
                connection.execute("""
                SELECT t.userId, t.movieId, ARG_MAX(t.liked, t.timestamp) AS liked
                FROM train_split t JOIN candidate_users q ON t.userId = q.userId
                GROUP BY t.userId, t.movieId ORDER BY t.userId, t.movieId
            """).fetchnumpy()
            )
            generator = HybridGenerator(
                CollaborativeGenerator(catalog, factors),
                CandidateGenerator(
                    catalog, retrieval["smoothing"], retrieval["content_weight"]
                ),
                hybrid,
            )
            print(
                f"Generating candidates for {len(users):,} validation users...",
                flush=True,
            )
            ranks, personalized = generate_candidates(
                generator, users, history, budget, threads
            )
            candidate_count = register_candidate_requests(
                connection, ranks, query_timestamp
            )

            print("Building frozen history, content and genre snapshots...", flush=True)
            prepare_snapshots(connection, feature_config)
            print(
                "Reconstructing validation features with masked labels...", flush=True
            )
            connection.execute(f"""
                CREATE TEMP TABLE parity_expected AS
                SELECT {columns(KEY_COLUMNS + FEATURE_COLUMNS)}
                FROM {quote_identifier(validation)}
            """)
            connection.execute("""
                CREATE TEMP VIEW parity_keys AS
                SELECT userId, movieId, timestamp FROM parity_expected
            """)
            build_query_features(
                connection, "parity_keys", "parity_actual", feature_config
            )
            tolerance = feature_config["optimization"]["equivalence"]
            parity = verify_parity(
                connection,
                "parity_expected",
                "parity_actual",
                atol=tolerance["absolute_tolerance"],
                rtol=tolerance["relative_tolerance"],
            )
            connection.execute("DROP TABLE parity_actual")

            print(
                "Building label-free features for retrieved catalog movies...",
                flush=True,
            )
            build_query_features(
                connection, "candidate_keys", "candidate_predictors", feature_config
            )
            connection.execute("DROP VIEW parity_keys")
            connection.execute("DROP TABLE parity_expected")
            connection.execute(f"""
                CREATE TEMP TABLE candidate_output AS
                SELECT {columns(KEY_COLUMNS, "p")}, r.retrieval_rank,
                       {columns(FEATURE_COLUMNS, "p")}
                FROM candidate_predictors p
                JOIN candidate_requests r USING (userId, movieId, timestamp)
            """)
            validate_feature_rows(
                connection, "candidate_output", CANDIDATE_SCHEMA, candidate_count
            )
            require_same_keys(connection, "candidate_requests", "candidate_output")
            invalid = connection.execute(f"""
                SELECT COUNT(*) FROM candidate_output
                WHERE timestamp != {query_timestamp} OR movie_is_cold != 0
                   OR retrieval_rank NOT BETWEEN 1 AND {budget}
            """).fetchall()[0][0]
            if invalid:
                raise ValueError(
                    "Invalid catalog candidate timestamp, movie or retrieval rank."
                )
            wrong_ranks = connection.execute("""
                SELECT COUNT(*) FROM (
                    SELECT userId FROM candidate_output GROUP BY userId
                    HAVING MIN(retrieval_rank) != 1
                        OR MAX(retrieval_rank) != COUNT(*)
                        OR COUNT(DISTINCT retrieval_rank) != COUNT(*)
                )
            """).fetchall()[0][0]
            if wrong_ranks:
                raise ValueError(
                    "Candidate retrieval ranks are not contiguous and unique."
                )
            # A separate evaluation-only query reads validation labels after all features exist.
            print("Verifying retrieval recall against saved benchmark...", flush=True)
            metrics = retrieval_audit(
                connection, validation, ranks, history, catalog, budget
            )
            verify_retrieval_metrics(metrics, reference["methods"][POLICY], budget)
            if personalized != reference["personalized_query_users"]:
                raise ValueError(
                    "Personalized cohort does not match the retrieval benchmark."
                )
            path = stage / "candidates.parquet"
            connection.execute(f"""
                COPY (
                    SELECT * FROM candidate_output ORDER BY userId, retrieval_rank
                ) TO {sql_literal(str(path))} (FORMAT PARQUET, COMPRESSION ZSTD)
            """)
            connection.execute(
                f"CREATE OR REPLACE TEMP VIEW candidate_export AS "
                f"SELECT * FROM read_parquet({sql_literal(str(path))})"
            )
            validate_feature_rows(
                connection, "candidate_export", CANDIDATE_SCHEMA, candidate_count
            )
            require_same_keys(connection, "candidate_output", "candidate_export")
            counts = connection.execute("""
                SELECT COUNT(*) FILTER (WHERE user_is_cold = 1),
                       COUNT(*) FILTER (WHERE movie_release_in_future = 1)
                FROM candidate_export
            """).fetchall()[0]
        report = {
            "status": "passed",
            "task": "catalog_candidate_features",
            "evaluation_partition": "validation",
            "test_evaluated": False,
            "sample_percentage": percentage,
            "seed": seed,
            "policy": POLICY,
            "candidate_budget": budget,
            "query_timestamp": query_timestamp,
            "query_timestamp_policy": "one_second_after_training_end",
            "training_rows": train_rows,
            "train_max_timestamp": train_max,
            "query_users": len(users),
            "personalized_users": personalized,
            "popularity_fallback_users": len(users) - personalized,
            "candidate_rows": candidate_count,
            "candidate_cold_user_rows": counts[0],
            "candidate_future_release_metadata_rows": counts[1],
            "predictor_count": len(FEATURE_COLUMNS),
            "output_columns": len(CANDIDATE_SCHEMA),
            "feature_columns": list(FEATURE_COLUMNS),
            "schema": [list(item) for item in CANDIDATE_SCHEMA],
            "targets_in_candidate_artifact": [],
            "observed_feature_parity": parity,
            "retrieval_metrics_reproduced": True,
            "retrieval_metrics": metrics,
            "feature_manifest_sha256": feature_hash,
            "dataset_audit_sha256": digest(audit_path),
            "retrieval_selection_sha256": digest(selection_path),
            "hybrid_report_sha256": digest(reference_path),
            "factor_artifact_sha256": selection["factor_artifact_sha256"],
            "artifact_manifest_sha256": selection["artifact_manifest_sha256"],
            "movie_metadata_sha256": digest(movie_path),
            "artifact": "candidates.parquet",
            "candidate_artifact_sha256": digest(path),
            "candidate_artifact_size_bytes": path.stat().st_size,
            "elapsed_seconds": round(perf_counter() - started, 4),
            "process_peak_memory_mib": round(peak_memory_mib(), 4),
            "artifact_directory": str(destination),
        }
        write_report(report, stage / "manifest.json")
        stage.rename(destination)
    write_report(report, report_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-percentage", type=int, default=1)
    args = parser.parse_args()
    report = run(args.sample_percentage)
    keys = (
        "status",
        "sample_percentage",
        "query_users",
        "candidate_rows",
        "query_timestamp",
        "predictor_count",
        "output_columns",
        "retrieval_metrics_reproduced",
        "elapsed_seconds",
        "process_peak_memory_mib",
        "artifact_directory",
    )
    summary = {key: report[key] for key in keys}
    parity = report["observed_feature_parity"]
    summary["parity"] = {
        key: parity[key]
        for key in (
            "passed",
            "rows",
            "feature_mismatches",
            "maximum_absolute_difference",
        )
    }
    summary["recall_known_macro@200"] = report["retrieval_metrics"]["metrics"]["200"][
        "recall_known_macro"
    ]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
