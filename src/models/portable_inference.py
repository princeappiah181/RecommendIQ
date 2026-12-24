"""Build and serve a portable, immutable RecommendIQ training-only bundle.

The offline builder requires the validated local project. The runtime requires
only the trusted bundle and matching Python packages. It does not register
training Parquet or access validation/test interactions. A query-local latest
history relation includes the real training boundary event so the unchanged
historical/affinity feature builders can enforce their original time guard.
"""

import argparse
import json
import shutil
import sys
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import numpy as np

from src.data.ingest import sql_literal
from src.features.history import load_feature_config
from src.features.resources import (
    configure_feature_connection,
    ensure_disk_capacity,
    peak_memory_mib,
)
from src.models.baselines import matching_audit
from src.models.candidate_features import columns, load_selection, prepare_snapshots
from src.models.catalog_reranking import require_fields
from src.models.collaborative_retrieval import (
    CollaborativeGenerator,
    LatentFactors,
    digest,
    load_collaborative_config,
)
from src.models.compare_ranking import read_json, safe_name, trusted_bundle
from src.models.dataset import (
    FEATURE_COLUMNS,
    INTERACTION_SCHEMA,
    load_feature_manifest,
    load_model_config,
    quote_identifier,
    register_source,
)
from src.models.final_catalog_evaluation import (
    BUDGET,
    POLICY,
    RANKER,
    SELECTED,
    load_frozen_ranker,
    verify_frozen_selection,
    verify_smoke_gate,
)
from src.models.hybrid_retrieval import HybridGenerator, load_hybrid_config
from src.models.inference import (
    DEFAULT_TOP_K,
    SMOKE_USERS_PER_COHORT,
    RecommendationEngine,
    load_verified_factors,
    smoke_reference_queries,
    validate_request,
    verify_recommendation_parity,
)
from src.models.prepare import write_report
from src.models.retrieval import (
    CandidateGenerator,
    Catalog,
    load_catalog,
    load_retrieval_config,
)
from src.models.train_ranking import load_ranking_config
from src.utils.config import resolve_path

BUNDLE_VERSION = "1.0.0"
DEFAULT_BUNDLE = "models/serving/recommendiq_frozen_v1"
DB_FILE = "serving.duckdb"
FACTOR_FILE = "factors.npz"
CATALOG_FILE = "catalog.npz"
RANKER_FILE = "xgboost_ranker.joblib"
RANKER_MANIFEST = "ranker_manifest.json"
FILES = (DB_FILE, FACTOR_FILE, CATALOG_FILE, RANKER_FILE, RANKER_MANIFEST)
SNAPSHOTS = (
    "user_history_snapshot",
    "movie_history_snapshot",
    "global_history_snapshot",
    "movie_content_features",
    "movie_genre_bridge",
    "user_genre_snapshot",
)
TABLES = (*SNAPSHOTS, "serving_history", "serving_boundary", "serving_movies")
FEATURE_SECTIONS = ("history", "content", "genre_affinity")
DEPENDENCIES = (
    "duckdb",
    "numpy",
    "scipy",
    "scikit-learn",
    "xgboost",
    "joblib",
    "pyarrow",
    "threadpoolctl",
    "pyyaml",
)


def runtime_versions():
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        **{name: version(name) for name in DEPENDENCIES},
    }


def inventory_file(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or non-regular serving file: {path.name}")
    return {"sha256": digest(path), "size_bytes": path.stat().st_size}


def verify_bundle_files(directory, manifest, expected_manifest_sha256=None):
    """Verify every immutable payload before opening DuckDB or deserializing models."""
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError("Portable manifest is missing or not a regular file.")
    if (
        expected_manifest_sha256 is not None
        and digest(manifest_path) != expected_manifest_sha256
    ):
        raise ValueError(
            "Portable bundle manifest checksum differs from its trusted pin."
        )
    if set(manifest["files"]) != set(FILES):
        raise ValueError("Portable bundle file inventory differs.")
    if {path.name for path in directory.iterdir()} != {*FILES, "manifest.json"}:
        raise ValueError("Unexpected or missing files in the portable bundle.")
    for name in FILES:
        if inventory_file(directory / name) != manifest["files"][name]:
            raise ValueError(f"Portable bundle file integrity check failed: {name}")


def table_inventory(connection, name):
    quoted = quote_identifier(name)
    count = connection.execute(f"SELECT COUNT(*) FROM {quoted}").fetchall()[0][0]
    schema = [
        [row[0], row[1]]
        for row in connection.execute(f"DESCRIBE SELECT * FROM {quoted}").fetchall()
    ]
    return {"rows": int(count), "schema": schema}


def create_serving_database(connection, path, timestamp, train_rows, catalog):
    """Copy original full-training aggregates and compact latest histories.

    The caller has already prepared the six canonical TEMP snapshots using the
    complete training interactions. The persistent store has no rating/relevance
    interaction columns and no future split. Training-liked labels are retained
    solely as inputs to the already selected retrieval policy.
    """
    if path.exists():
        raise FileExistsError("Serving database already exists.")
    connection.execute(f"ATTACH {sql_literal(str(path))} AS serving_store").fetchall()
    try:
        for table in SNAPSHOTS:
            name = quote_identifier(table)
            connection.execute(f"""
                CREATE TABLE serving_store.main.{name} AS SELECT * FROM {name}
            """).fetchall()
        # Preserve physical user ordering for DuckDB row-group pruning.
        connection.execute("SET preserve_insertion_order = true").fetchall()
        connection.execute("""
            CREATE TABLE serving_store.main.serving_history AS
            SELECT userId, movieId,
                   CAST(ARG_MAX(liked, timestamp) AS UTINYINT) AS liked,
                   CAST(MAX(timestamp) AS BIGINT) AS timestamp
            FROM train_split
            GROUP BY userId, movieId
            ORDER BY userId, movieId
        """).fetchall()
        connection.execute("""
            CREATE TABLE serving_store.main.serving_boundary AS
            SELECT userId, movieId, liked, timestamp
            FROM serving_store.main.serving_history
            ORDER BY timestamp DESC, userId, movieId LIMIT 1
        """).fetchall()
        connection.execute("""
            CREATE TABLE serving_store.main.serving_movies AS
            SELECT m.movieId, m.title, m.genres
            FROM movies m JOIN movie_history_snapshot h ON m.movieId = h.movieId
            ORDER BY m.movieId
        """).fetchall()
    finally:
        connection.execute("DETACH serving_store").fetchall()

    with (
        TemporaryDirectory(prefix="recommendiq_audit_") as audit_temp,
        duckdb.connect(str(path), read_only=True) as check,
    ):
        check.execute(f"SET temp_directory = {sql_literal(audit_temp)}").fetchall()
        check.execute("SET max_temp_directory_size = '5GiB'").fetchall()
        check.execute("SET threads = 2").fetchall()
        check.execute("SET memory_limit = '3GB'").fetchall()
        inventory = {name: table_inventory(check, name) for name in TABLES}
        pairs, n_users, n_movies, latest, invalid = check.execute("""
            SELECT COUNT(*), COUNT(DISTINCT userId), COUNT(DISTINCT movieId),
                   MAX(timestamp), COUNT(*) FILTER (
                       WHERE userId IS NULL OR movieId IS NULL OR liked IS NULL
                          OR timestamp IS NULL OR userId <= 0 OR movieId <= 0
                          OR liked NOT IN (0, 1)
                   )
            FROM serving_history
        """).fetchall()[0]
        boundary = check.execute("SELECT * FROM serving_boundary").fetchall()
        movie_ids = check.execute(
            "SELECT movieId FROM serving_movies ORDER BY movieId"
        ).fetchnumpy()["movieId"]
        if (
            not 0 < pairs <= train_rows
            or n_users != inventory["user_history_snapshot"]["rows"]
            or n_movies != len(catalog.movie_ids)
            or latest != timestamp
            or invalid
            or len(boundary) != 1
            or boundary[0][3] != timestamp
            or inventory["global_history_snapshot"]["rows"] != 1
            or not np.array_equal(movie_ids, catalog.movie_ids)
        ):
            raise ValueError(
                "Persistent serving data does not conserve the training state."
            )
        return inventory


def write_catalog(path, catalog):
    np.savez(
        path,
        movie_ids=catalog.movie_ids,
        counts=catalog.counts,
        positive_counts=catalog.positive_counts,
        genres=catalog.genres,
    )


def read_catalog(path):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"movie_ids", "counts", "positive_counts", "genres"}:
            raise ValueError("Portable catalog arrays differ from their contract.")
        return Catalog(**{name: data[name] for name in data.files})


def load_portable_assets(directory, expected_manifest_sha256=None):
    """Load only verified bundle files; no original project config/data accessed."""
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    require_fields(
        manifest,
        {
            "status": "passed",
            "task": "portable_frozen_recommendation_bundle",
            "bundle_version": BUNDLE_VERSION,
            "ranking_policy": SELECTED,
            "retrieval_policy": POLICY,
            "candidate_budget": BUDGET,
            "retrieval_weight": 0.75,
            "ranker_weight": 0.25,
            "feature_columns": list(FEATURE_COLUMNS),
            "runtime_versions": runtime_versions(),
            "models_refit": False,
            "validation_interactions_accessed": False,
            "test_interactions_accessed": False,
        },
        "Portable serving manifest",
    )
    verify_bundle_files(directory, manifest, expected_manifest_sha256)
    provenance = manifest["provenance"]
    if (
        manifest["query_timestamp"] != provenance["train_max_timestamp"] + 1
        or set(manifest["feature_config"]) != set(FEATURE_SECTIONS)
        or set(manifest["tables"]) != set(TABLES)
        or manifest["files"][FACTOR_FILE]["sha256"]
        != provenance["factor_artifact_sha256"]
        or manifest["files"][RANKER_FILE]["sha256"]
        != provenance["ranker_artifact_sha256"]
        or manifest["files"][RANKER_MANIFEST]["sha256"]
        != provenance["ranker_manifest_sha256"]
    ):
        raise ValueError("Portable model or training boundary provenance differs.")
    catalog = read_catalog(directory / CATALOG_FILE)
    factors = LatentFactors.read(directory / FACTOR_FILE)
    if (
        len(catalog.movie_ids) != provenance["training_catalog_movies"]
        or not np.array_equal(catalog.movie_ids, factors.movie_ids)
        or factors.singular_values.size != manifest["svd_components"]
    ):
        raise ValueError("Portable catalog or factors differ.")
    rank_manifest = read_json(directory / RANKER_MANIFEST)
    require_fields(
        rank_manifest,
        {
            "status": "passed",
            "task": "ranking",
            "test_evaluated": False,
            "feature_columns": list(FEATURE_COLUMNS),
            "feature_manifest_sha256": provenance["feature_manifest_sha256"],
        },
        "Portable ranker manifest",
    )
    info = rank_manifest["models"][RANKER]
    if info["artifact_sha256"] != provenance["ranker_artifact_sha256"]:
        raise ValueError("Portable ranker provenance differs.")
    # Deserialize only the user's own trusted, verified artifact. Hashes alone
    # do not authenticate a bundle whose manifest can also be replaced.
    ranker = trusted_bundle(directory, RANKER, info, "ranking", FEATURE_COLUMNS)[
        "estimator"
    ]
    return directory, manifest, catalog, factors, ranker


def prepare_query_training(connection, user_id, train_end):
    """Materialize only the user's latest train pairs plus the true boundary event.

    The base engine queries train_split ONLY for user-specific latest history and
    MAX(timestamp) temporal guards. Aggregate feature snapshots are already
    frozen from the complete event history, never recomputed from this slice.
    The extra boundary row is a genuine observed training pair from a different
    user, not a fabricated data row; user_history filters it out.
    """
    validate_request(user_id, 1)
    connection.execute(
        """
        CREATE TEMP TABLE train_split AS
        SELECT userId, movieId, liked, timestamp
        FROM serving_history WHERE userId = ?
        UNION ALL
        SELECT userId, movieId, liked, timestamp
        FROM serving_boundary WHERE userId != ?
    """,
        [user_id, user_id],
    ).fetchall()
    maximum = connection.execute("SELECT MAX(timestamp) FROM train_split").fetchall()[
        0
    ][0]
    if maximum != train_end:
        raise ValueError("Query-local history lost the true training cutoff.")


class PortableRecommendationEngine(RecommendationEngine):
    """Use the exact Phase 8A engine with an isolated, query-local train relation."""

    @classmethod
    def open(cls, bundle_directory, expected_manifest_sha256=None):
        started = perf_counter()
        directory, manifest, catalog, factors, ranker = load_portable_assets(
            bundle_directory, expected_manifest_sha256
        )
        threads = manifest["threads"]
        if type(threads) is not int or threads < 1:
            raise ValueError("Invalid portable serving thread count.")
        retrieval = manifest["retrieval_settings"]
        hybrid = manifest["hybrid_settings"]
        generator = HybridGenerator(
            CollaborativeGenerator(catalog, factors),
            CandidateGenerator(
                catalog, retrieval["smoothing"], retrieval["content_weight"]
            ),
            hybrid,
        )
        runtime_temp = TemporaryDirectory(prefix="recommendiq_serve_")
        connection = None
        try:
            connection = duckdb.connect(str(directory / DB_FILE), read_only=True)
            connection.execute(
                f"SET temp_directory = {sql_literal(runtime_temp.name)}"
            ).fetchall()
            connection.execute("SET max_temp_directory_size = '5GiB'").fetchall()
            connection.execute(f"SET threads = {threads}").fetchall()
            connection.execute("SET memory_limit = '3GB'").fetchall()
            connection.execute("SET preserve_insertion_order = false").fetchall()
            # No runtime scan of the millions of history rows merely to verify
            # the file: the database SHA256 was checked before opening.
            observed_tables = {
                row[0]
                for row in connection.execute("""
                    SELECT table_name FROM information_schema.tables
                    WHERE table_schema = 'main' AND table_type = 'BASE TABLE'
                """).fetchall()
            }
            if observed_tables != set(TABLES):
                raise ValueError("Unexpected persistent serving database relations.")
            for name in TABLES:
                schema = [
                    [row[0], row[1]]
                    for row in connection.execute(
                        f"DESCRIBE SELECT * FROM {quote_identifier(name)}"
                    ).fetchall()
                ]
                if schema != manifest["tables"][name]["schema"]:
                    raise ValueError(f"Portable table schema differs: {name}")
            boundary = connection.execute("SELECT * FROM serving_boundary").fetchall()
            if len(boundary) != 1 or boundary[0][3] != manifest["query_timestamp"] - 1:
                raise ValueError("Portable training cutoff differs.")
            rows = connection.execute(
                "SELECT movieId, title, genres FROM serving_movies ORDER BY movieId"
            ).fetchall()
            if not np.array_equal([row[0] for row in rows], catalog.movie_ids) or any(
                not isinstance(t, str) or not isinstance(g, str) for _, t, g in rows
            ):
                raise ValueError(
                    "Serving movie metadata differs from the frozen catalog."
                )
            movie_metadata = {
                int(movie): (title, genres) for movie, title, genres in rows
            }
            provenance = {
                **manifest["provenance"],
                "bundle_version": BUNDLE_VERSION,
                "bundle_manifest_sha256": digest(directory / "manifest.json"),
                "startup_seconds": round(perf_counter() - started, 4),
                "portable": True,
            }
            engine = cls(
                connection,
                generator,
                ranker,
                movie_metadata,
                manifest["feature_config"],
                manifest["query_timestamp"],
                threads,
                provenance,
            )
            engine._runtime_temp = runtime_temp
        except BaseException:
            if connection is not None:
                connection.close()
            runtime_temp.cleanup()
            raise
        return engine

    def close(self):
        # Clean up process-local spill storage, never writing to the immutable bundle.
        super().close()
        temporary = getattr(self, "_runtime_temp", None)
        if temporary is not None:
            temporary.cleanup()

    def recommend(self, user_id: int, top_k: int = DEFAULT_TOP_K):
        validate_request(user_id, top_k)
        started = perf_counter()
        # The parent's RLock is reentrant. Both the query-local slice and the
        # parent's candidate relations are isolated for the entire request.
        with self._lock:
            if self._closed:
                raise RuntimeError("Recommendation engine is closed.")
            try:
                prepare_query_training(self._connection, user_id, self._timestamp - 1)
                result = super().recommend(user_id, top_k)
            finally:
                self._connection.execute("DROP TABLE IF EXISTS train_split").fetchall()
        return replace(result, elapsed_ms=round((perf_counter() - started) * 1000, 4))


def build_bundle(destination):
    """Build a fresh training-only, content-addressed bundle from validated sources."""
    started = perf_counter()
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(
            "Portable bundle exists; never overwrite a published version."
        )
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
    selection, _, selection_hash = verify_frozen_selection(reports, metadata)
    smoke_hash = verify_smoke_gate(reports, selection_hash, feature_hash)
    local_path = reports / "inference_smoke.json"
    local = read_json(local_path)
    require_fields(
        local,
        {
            "status": "passed",
            "task": "local_frozen_recommendation_inference",
            "ranking_policy": SELECTED,
            "retrieval_policy": POLICY,
            "models_refit": False,
            "test_interactions_accessed": False,
            "validation_interactions_accessed": False,
            "candidate_key_mismatches": 0,
            "recommendation_rank_mismatches": 0,
            "reference_queries": 2 * SMOKE_USERS_PER_COHORT,
            "reference_candidate_rows": 2 * SMOKE_USERS_PER_COHORT * BUDGET,
            "repeated_query_and_top_k_parity": True,
            "unseen_user_fallback_passed": True,
        },
        "Required Phase 8A inference smoke",
    )
    current = load_feature_config()
    feature_config = {
        section: feature_manifest["feature_config"][section]
        for section in FEATURE_SECTIONS
    }
    if any(feature_config[section] != current[section] for section in FEATURE_SECTIONS):
        raise ValueError("Feature semantics changed since training.")
    retrieval = load_retrieval_config("configs/retrieval.yaml")
    hybrid = load_hybrid_config("configs/hybrid_retrieval.yaml")
    collaborative = load_collaborative_config("configs/collaborative.yaml")
    retrieval_path, retrieval_selection = load_selection(
        reports, feature_hash, retrieval, hybrid
    )
    if digest(retrieval_path) != selection["retrieval_selection_sha256"]:
        raise ValueError("Frozen retrieval selection differs.")
    _, ranker_provenance = load_frozen_ranker(reports, metadata, selection)
    rank_selection = read_json(reports / "ranking_selection.json")
    rank_dir = resolve_path(
        load_ranking_config()["artifacts"]["directory"]
    ) / safe_name(rank_selection["ranking_run"])
    factor_dir = resolve_path(retrieval_selection["artifact_directory"])
    configured = (
        resolve_path(collaborative["artifacts"]["directory"])
        / collaborative["artifacts"]["run_name"]
    )
    if factor_dir != configured:
        raise ValueError("Frozen SVD artifact path differs from configuration.")
    movie_path = resolve_path("data/processed/movielens/movies.parquet")
    provenance = {
        "feature_manifest_sha256": feature_hash,
        "recommendation_selection_sha256": selection_hash,
        "retrieval_selection_sha256": selection["retrieval_selection_sha256"],
        "ranking_selection_sha256": selection["ranking_selection_sha256"],
        "validation_smoke_report_sha256": smoke_hash,
        "factor_artifact_sha256": retrieval_selection["factor_artifact_sha256"],
        "factor_manifest_sha256": retrieval_selection["artifact_manifest_sha256"],
        **ranker_provenance,
        "movie_metadata_sha256": digest(movie_path),
    }
    require_fields(
        local["provenance"], provenance, "Verified local inference provenance"
    )
    baseline = read_json(reports / "final_catalog_validation_smoke.json")
    require_fields(
        baseline,
        {
            key: value
            for key, value in provenance.items()
            if key not in ("validation_smoke_report_sha256",)
        },
        "Original frozen catalog smoke provenance",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    ensure_disk_capacity(
        destination.parent,
        current["optimization"]["resources"]["minimum_free_disk_gib"],
    )
    threads = config["resources"]["threads"]
    with TemporaryDirectory(prefix=".serving_", dir=destination.parent) as work:
        stage = Path(work) / "artifact"
        stage.mkdir()
        with duckdb.connect() as connection:
            configure_feature_connection(connection, current["optimization"])
            train = register_source(connection, feature_root, feature_manifest, "train")
            interaction_columns = tuple(name for name, _ in INTERACTION_SCHEMA)
            connection.execute(f"""
                CREATE TEMP VIEW train_split AS
                SELECT {columns(interaction_columns)} FROM {quote_identifier(train)}
            """).fetchall()
            train_rows, train_end = connection.execute(
                "SELECT COUNT(*), MAX(timestamp) FROM train_split"
            ).fetchall()[0]
            require_fields(
                local["provenance"],
                {"training_rows": train_rows, "train_max_timestamp": train_end},
                "Inference training cutoff",
            )
            if train_rows != config["dataset"]["expected_rows"]["train"]:
                raise ValueError("Training row count differs from model contract.")
            print(
                "Building portable training-only catalog and feature snapshots...",
                flush=True,
            )
            catalog = load_catalog(connection, train)
            load_verified_factors(
                factor_dir,
                retrieval_selection,
                collaborative,
                feature_hash,
                seed,
                train_rows,
                train_end,
                catalog,
            )
            if len(catalog.movie_ids) != local["provenance"]["training_catalog_movies"]:
                raise ValueError("Training catalog differs from Phase 8A.")
            connection.execute(f"""
                CREATE TEMP VIEW movies AS
                SELECT * FROM read_parquet({sql_literal(str(movie_path))})
            """).fetchall()
            prepare_snapshots(connection, feature_config)
            max_user = connection.execute(
                "SELECT MAX(userId) FROM user_history_snapshot"
            ).fetchall()[0][0]
            require_fields(
                local["provenance"],
                {"max_training_user_id": max_user},
                "Training users",
            )
            print(
                "Materializing latest user-movie histories and immutable serving database...",
                flush=True,
            )
            tables = create_serving_database(
                connection, stage / DB_FILE, train_end, train_rows, catalog
            )
        write_catalog(stage / CATALOG_FILE, catalog)
        shutil.copyfile(factor_dir / FACTOR_FILE, stage / FACTOR_FILE)
        shutil.copyfile(rank_dir / RANKER_FILE, stage / RANKER_FILE)
        shutil.copyfile(rank_dir / "manifest.json", stage / RANKER_MANIFEST)
        files = {name: inventory_file(stage / name) for name in FILES}
        provenance.update(
            {
                "training_rows": train_rows,
                "train_max_timestamp": train_end,
                "training_catalog_movies": len(catalog.movie_ids),
                "max_training_user_id": int(max_user),
                "local_inference_smoke_sha256": digest(local_path),
            }
        )
        manifest = {
            "status": "passed",
            "task": "portable_frozen_recommendation_bundle",
            "bundle_version": BUNDLE_VERSION,
            "ranking_policy": SELECTED,
            "retrieval_policy": POLICY,
            "candidate_budget": BUDGET,
            "retrieval_weight": 0.75,
            "ranker_weight": 0.25,
            "feature_columns": list(FEATURE_COLUMNS),
            "feature_config": feature_config,
            "retrieval_settings": retrieval,
            "hybrid_settings": hybrid,
            "svd_components": collaborative["n_components"],
            "query_timestamp": train_end + 1,
            "models_refit": False,
            "validation_interactions_accessed": False,
            "test_interactions_accessed": False,
            "runtime_versions": runtime_versions(),
            "threads": threads,
            "provenance": provenance,
            "tables": tables,
            "files": files,
            "total_payload_mib": round(
                sum(item["size_bytes"] for item in files.values()) / 1024**2, 4
            ),
            "elapsed_seconds": round(perf_counter() - started, 4),
            "process_peak_memory_mib": round(peak_memory_mib(), 4),
        }
        write_report(manifest, stage / "manifest.json")
        # Prove the bundle is self-contained and readable before publishing it.
        with PortableRecommendationEngine.open(stage) as engine:
            result = engine.recommend(int(max_user) + 1, DEFAULT_TOP_K)
            if (
                not result.user_is_cold
                or result.retrieval_personalized
                or result.candidate_count != BUDGET
                or len(result.recommendations) != DEFAULT_TOP_K
            ):
                raise ValueError("Portable pre-publication cold-start check failed.")
        manifest["prepublication_cold_start_passed"] = True
        manifest["elapsed_seconds"] = round(perf_counter() - started, 4)
        manifest["process_peak_memory_mib"] = round(peak_memory_mib(), 4)
        write_report(manifest, stage / "manifest.json")
        verify_bundle_files(stage, manifest)
        if destination.exists():
            raise FileExistsError("Portable bundle appeared during the build.")
        stage.rename(destination)
    return manifest


def run_portable_smoke(engine, reports):
    """Compare against existing label-free validation scores and local latency."""
    started = perf_counter()
    report_path = reports / "portable_inference_smoke.json"
    if report_path.exists():
        raise FileExistsError("Portable smoke report exists; preserve prior evidence.")
    provenance = engine.provenance
    local_path = reports / "inference_smoke.json"
    reference_path = reports / "final_catalog_validation_smoke.json"
    if (
        digest(local_path) != provenance["local_inference_smoke_sha256"]
        or digest(reference_path) != provenance["validation_smoke_report_sha256"]
    ):
        raise ValueError("Prior smoke evidence differs from portable bundle.")
    local = read_json(local_path)
    reference = read_json(reference_path)
    cases = smoke_reference_queries(
        resolve_path(reference["artifact_directory"]), reference["artifact_shards"]
    )
    timings = []
    difference = 0.0
    rows = 0
    for user, expected in cases:
        result = engine.recommend(user, BUDGET)
        difference = max(difference, verify_recommendation_parity(result, expected))
        timings.append(result.elapsed_ms)
        rows += result.candidate_count
        print(
            f"User {user}: {'cold' if result.user_is_cold else 'warm'}; "
            f"{result.candidate_count} candidates; {result.elapsed_ms:.2f} ms; parity passed",
            flush=True,
        )
    user, _ = cases[0]
    first = engine.recommend(user, BUDGET)
    second = engine.recommend(user, DEFAULT_TOP_K)
    if second.recommendations != first.recommendations[:DEFAULT_TOP_K]:
        raise ValueError("Portable repeated query or top-K parity differs.")
    cold = engine.recommend(provenance["max_training_user_id"] + 1, DEFAULT_TOP_K)
    if (
        not cold.user_is_cold
        or cold.retrieval_personalized
        or cold.training_seen_movies
        or cold.candidate_count != BUDGET
        or len(cold.recommendations) != DEFAULT_TOP_K
    ):
        raise ValueError("Portable unseen-user fallback differs.")
    median = float(np.median(timings))
    p95 = float(np.quantile(timings, 0.95))
    old_median = local["latency_ms"]["median"]
    old_p95 = local["latency_ms"]["p95"]
    report = {
        "status": "passed",
        "task": "portable_frozen_recommendation_inference",
        "ranking_policy": SELECTED,
        "retrieval_policy": POLICY,
        "models_refit": False,
        "training_parquet_accessed": False,
        "test_interactions_accessed": False,
        "validation_interactions_accessed": False,
        "warm_reference_queries": SMOKE_USERS_PER_COHORT,
        "cold_reference_queries": SMOKE_USERS_PER_COHORT,
        "reference_candidate_rows": rows,
        "candidate_key_mismatches": 0,
        "recommendation_rank_mismatches": 0,
        "maximum_ranker_absolute_difference": difference,
        "unseen_user_fallback_passed": True,
        "repeated_query_and_top_k_parity": True,
        "latency_ms": {
            "minimum": round(float(np.min(timings)), 4),
            "median": round(median, 4),
            "p95": round(p95, 4),
            "maximum": round(float(np.max(timings)), 4),
            "observations": len(timings),
        },
        "baseline_latency_ms": local["latency_ms"],
        "median_speedup": round(old_median / median, 4),
        "p95_speedup": round(old_p95 / p95, 4),
        "median_runtime_reduction_pct": round(100 * (1 - median / old_median), 4),
        "latency_qualification": (
            "same 16 sequential reference queries; separate local runs; "
            "includes per-query history materialization; excludes startup and network"
        ),
        "startup_seconds": provenance["startup_seconds"],
        "baseline_startup_seconds": local["startup_seconds"],
        "elapsed_seconds": round(perf_counter() - started, 4),
        "process_peak_memory_mib": round(peak_memory_mib(), 4),
        "provenance": provenance,
    }
    write_report(report, report_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--build", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--user-id", type=int)
    parser.add_argument("--bundle", default=DEFAULT_BUNDLE)
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()
    bundle = resolve_path(args.bundle)
    if args.build:
        if args.expected_manifest_sha256 is not None:
            parser.error("A manifest hash pin can only verify an existing bundle.")
        manifest = build_bundle(bundle)
        report = {
            "status": manifest["status"],
            "bundle_directory": str(bundle),
            "bundle_manifest_sha256": digest(bundle / "manifest.json"),
            "payload_mib": manifest["total_payload_mib"],
            "prepublication_cold_start_passed": manifest[
                "prepublication_cold_start_passed"
            ],
            "training_rows": manifest["provenance"]["training_rows"],
            "latest_user_movie_pairs": manifest["tables"]["serving_history"]["rows"],
            "training_catalog_movies": manifest["provenance"][
                "training_catalog_movies"
            ],
            "elapsed_seconds": manifest["elapsed_seconds"],
            "process_peak_memory_mib": manifest["process_peak_memory_mib"],
            "files": manifest["files"],
        }
    else:
        if not args.smoke:
            validate_request(args.user_id, args.top_k)
        with PortableRecommendationEngine.open(
            bundle, args.expected_manifest_sha256
        ) as engine:
            if args.smoke:
                reports = resolve_path(load_model_config()["reports"]["directory"])
                report = run_portable_smoke(engine, reports)
            else:
                report = asdict(engine.recommend(args.user_id, args.top_k))
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
