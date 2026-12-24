"""Local read-only recommendation inference using the independently evaluated policy.

Only training rows and immutable validation selection evidence are used. The
process keeps frozen feature snapshots and the catalog in memory; no training,
validation/test interaction loading, weight tuning, or persistence of user
requests occurs. This is the local inference engine, not a network server.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from threading import RLock
from time import perf_counter

import duckdb
import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from src.data.ingest import sql_literal
from src.features.history import load_feature_config
from src.features.resources import configure_feature_connection, peak_memory_mib
from src.models.baselines import matching_audit
from src.models.candidate_features import (
    CANDIDATE_SCHEMA,
    KEY_COLUMNS,
    build_query_features,
    columns,
    generate_candidates,
    load_selection,
    prepare_snapshots,
    register_candidate_requests,
    require_same_keys,
    validate_feature_rows,
)
from src.models.catalog_reranking import checked_vector, require_fields
from src.models.collaborative_retrieval import (
    CollaborativeGenerator,
    LatentFactors,
    digest,
    load_collaborative_config,
)
from src.models.compare_ranking import read_json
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
    SELECTED,
    cleanup_batch,
    load_batch_matrix,
    load_frozen_ranker,
    read_shard,
    score_frozen_policy,
    verify_frozen_selection,
    verify_smoke_gate,
)
from src.models.hybrid_retrieval import HybridGenerator, load_hybrid_config
from src.models.prepare import write_report
from src.models.retrieval import CandidateGenerator, load_catalog, load_retrieval_config
from src.utils.config import resolve_path

MAX_USER_ID = 2**31 - 1
DEFAULT_TOP_K = 10
SMOKE_USERS_PER_COHORT = 8


@dataclass(frozen=True)
class Recommendation:
    movie_id: int
    title: str
    genres: str
    rank: int
    retrieval_rank: int
    score: float
    ranker_score: float


@dataclass(frozen=True)
class RecommendationResult:
    user_id: int
    requested_top_k: int
    candidate_count: int
    user_is_cold: bool
    training_seen_movies: int
    retrieval_personalized: bool
    retrieval_policy: str
    ranking_policy: str
    query_timestamp: int
    recommendations: tuple[Recommendation, ...]
    elapsed_ms: float


def validate_request(user_id: int, top_k: int) -> None:
    """Reject booleans, floats, negative IDs and excessive output sizes."""
    if type(user_id) is not int or not 1 <= user_id <= MAX_USER_ID:
        raise ValueError("user_id must be an integer from 1 to 2147483647.")
    if type(top_k) is not int or not 1 <= top_k <= BUDGET:
        raise ValueError("top_k must be an integer from 1 to 200.")


def load_verified_factors(
    directory, selection, settings, feature_hash, seed, train_rows, train_end, catalog
):
    """Read the selected immutable factors; deliberately provide no fit fallback."""
    manifest_path = directory / "manifest.json"
    path = directory / "factors.npz"
    if (
        digest(manifest_path) != selection["artifact_manifest_sha256"]
        or digest(path) != selection["factor_artifact_sha256"]
    ):
        raise ValueError("Selected SVD artifact checksum differs.")
    report = read_json(manifest_path)
    require_fields(
        report,
        {
            "status": "passed",
            "task": "implicit_positive_svd",
            "training_partition": "train",
            "test_evaluated": False,
            "validation_used_for_fit": False,
            "interaction_weighting": "binary latest liked training user-movie pairs",
            "n_components": settings["n_components"],
            "n_iter": settings["n_iter"],
            "sklearn_version": sklearn.__version__,
            "scipy_version": scipy.__version__,
            "duckdb_version": duckdb.__version__,
            "numpy_version": np.__version__,
            "feature_manifest_sha256": feature_hash,
            "seed": seed,
            "training_rows": train_rows,
            "train_max_timestamp": train_end,
            "training_catalog_movies": len(catalog.movie_ids),
            "artifact": "factors.npz",
            "artifact_sha256": selection["factor_artifact_sha256"],
        },
        "Serving SVD factors",
    )
    factors = LatentFactors.read(path)
    if (
        not np.array_equal(factors.movie_ids, catalog.movie_ids)
        or factors.singular_values.size != settings["n_components"]
        or [len(factors.user_ids), len(factors.movie_ids)] != report["matrix_shape"]
        or int(factors.item_support.sum()) != report["positive_pairs"]
    ):
        raise ValueError("SVD inventory differs from the training catalog.")
    return factors


def load_movie_metadata(connection, catalog):
    """Return display metadata for every training-known candidate movie."""
    rows = connection.execute("""
        SELECT m.movieId, m.title, m.genres
        FROM movies m JOIN movie_history_snapshot h ON m.movieId = h.movieId
        ORDER BY m.movieId
    """).fetchall()
    if not np.array_equal([row[0] for row in rows], catalog.movie_ids):
        raise ValueError("Serving display metadata differs from the training catalog.")
    if any(
        not isinstance(title, str) or not isinstance(genres, str)
        for _, title, genres in rows
    ):
        raise ValueError("Invalid movie display metadata.")
    return {int(movie): (title, genres) for movie, title, genres in rows}


def user_history(connection, user_id):
    """Read one user's latest train-only user/movie interactions in key order."""
    values = connection.execute(
        """
        SELECT movieId, CAST(ARG_MAX(liked, timestamp) AS UTINYINT) AS liked
        FROM train_split
        WHERE userId = ?
        GROUP BY movieId ORDER BY movieId
    """,
        [user_id],
    ).fetchnumpy()
    seen = np.asarray(values["movieId"], dtype=np.int32)
    liked = np.asarray(values["liked"], dtype=np.uint8)
    if (
        seen.ndim != 1
        or seen.shape != liked.shape
        or np.any(seen <= 0)
        or np.any(seen[1:] <= seen[:-1])
        or not np.isin(liked, (0, 1)).all()
    ):
        raise ValueError("Invalid frozen user history.")
    return seen, liked


class RecommendationEngine:
    """Long-lived, serialized query engine retaining one set of frozen snapshots.

    The lock protects the reusable DuckDB connection and temporary relations.
    Future API workers must create one engine per process and close it on
    shutdown. This local version deliberately retains a training Parquet
    dependency for history and temporal checks, not test or validation rows.
    """

    def __init__(
        self,
        connection,
        generator,
        ranker,
        movie_metadata,
        feature_config,
        timestamp,
        threads,
        provenance,
    ):
        self._connection = connection
        self._generator = generator
        self._ranker = ranker
        self._movie_metadata = movie_metadata
        self._feature_config = feature_config
        self._timestamp = timestamp
        self._threads = threads
        self._provenance = dict(provenance)
        self._lock = RLock()
        self._closed = False

    @classmethod
    def open(cls):
        """Fail closed on any model/data/provenance mismatch; never refit."""
        started = perf_counter()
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
        smoke = read_json(reports / "final_catalog_validation_smoke.json")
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
        current = load_feature_config()
        for section in ("history", "content", "genre_affinity"):
            if feature_config[section] != current[section]:
                raise ValueError(f"Serving feature semantics differ: {section}")
        movie_path = resolve_path("data/processed/movielens/movies.parquet")
        movie_hash = digest(movie_path)
        require_fields(
            smoke,
            {
                "retrieval_selection_sha256": selection["retrieval_selection_sha256"],
                "ranking_selection_sha256": selection["ranking_selection_sha256"],
                "factor_artifact_sha256": retrieval_selection["factor_artifact_sha256"],
                "factor_manifest_sha256": retrieval_selection[
                    "artifact_manifest_sha256"
                ],
                "movie_metadata_sha256": movie_hash,
                **ranker_provenance,
            },
            "Passed validation smoke provenance",
        )
        directory = resolve_path(retrieval_selection["artifact_directory"])
        configured = (
            resolve_path(collaborative["artifacts"]["directory"])
            / collaborative["artifacts"]["run_name"]
        )
        if directory != configured or not directory.is_dir():
            raise ValueError("Frozen SVD artifact directory is unavailable.")
        threads = config["resources"]["threads"]
        if type(threads) is not int or threads < 1:
            raise ValueError("Invalid serving thread count.")
        connection = duckdb.connect()
        try:
            configure_feature_connection(connection, current["optimization"])
            # Only the training partition is registered. No validation or test
            # interactions are used to identify users, create features, or score.
            train = register_source(connection, feature_root, feature_manifest, "train")
            interaction_columns = tuple(name for name, _ in INTERACTION_SCHEMA)
            connection.execute(f"""
                CREATE TEMP VIEW train_split AS
                SELECT {columns(interaction_columns)} FROM {quote_identifier(train)}
            """).fetchall()
            train_rows, train_end = connection.execute(
                "SELECT COUNT(*), MAX(timestamp) FROM train_split"
            ).fetchall()[0]
            if (
                train_rows != config["dataset"]["expected_rows"]["train"]
                or train_rows != smoke["training_rows"]
                or train_end != smoke["train_max_timestamp"]
                or train_end + 1 != smoke["query_timestamp"]
            ):
                raise ValueError("Serving training population or cutoff differs.")
            print(
                "Loading training catalog and frozen recommendation models...",
                flush=True,
            )
            catalog = load_catalog(connection, train)
            factors = load_verified_factors(
                directory,
                retrieval_selection,
                collaborative,
                feature_hash,
                seed,
                train_rows,
                train_end,
                catalog,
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
            """).fetchall()
            print("Preparing serving snapshots from training data only...", flush=True)
            prepare_snapshots(connection, feature_config)
            movie_metadata = load_movie_metadata(connection, catalog)
            if len(movie_metadata) != smoke["training_catalog_movies"]:
                raise ValueError(
                    "Serving catalog size differs from the verified catalog."
                )
            max_user = connection.execute(
                "SELECT MAX(userId) FROM user_history_snapshot"
            ).fetchall()[0][0]
            provenance = {
                "feature_manifest_sha256": feature_hash,
                "recommendation_selection_sha256": selection_hash,
                "retrieval_selection_sha256": selection["retrieval_selection_sha256"],
                "ranking_selection_sha256": selection["ranking_selection_sha256"],
                "validation_smoke_report_sha256": smoke_hash,
                "factor_artifact_sha256": retrieval_selection["factor_artifact_sha256"],
                "factor_manifest_sha256": retrieval_selection[
                    "artifact_manifest_sha256"
                ],
                **ranker_provenance,
                "movie_metadata_sha256": movie_hash,
                "training_rows": train_rows,
                "train_max_timestamp": train_end,
                "training_catalog_movies": len(catalog.movie_ids),
                "max_training_user_id": int(max_user),
                "startup_seconds": round(perf_counter() - started, 4),
            }
            engine = cls(
                connection,
                generator,
                ranker,
                movie_metadata,
                feature_config,
                int(train_end) + 1,
                threads,
                provenance,
            )
        except BaseException:
            connection.close()
            raise
        return engine

    @property
    def provenance(self):
        return dict(self._provenance)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self):
        with self._lock:
            if not self._closed:
                self._connection.close()
                self._closed = True

    def recommend(
        self, user_id: int, top_k: int = DEFAULT_TOP_K
    ) -> RecommendationResult:
        """Always score the full candidate budget, then truncate the final ranking."""
        validate_request(user_id, top_k)
        started = perf_counter()
        with self._lock:
            if self._closed:
                raise RuntimeError("Recommendation engine is closed.")
            connection = self._connection
            seen, latest_liked = user_history(connection, user_id)
            n_seen = len(seen)
            cold = not n_seen
            available = len(self._generator.catalog.movie_ids) - n_seen
            if (
                available < 0
                or not np.isin(seen, self._generator.catalog.movie_ids).all()
            ):
                raise ValueError("User history differs from the training catalog.")
            recommendations = ()
            count = 0
            personalized = False
            if available:
                ranks, personalized_count = generate_candidates(
                    self._generator,
                    [user_id],
                    {user_id: (seen, latest_liked)},
                    BUDGET,
                    self._threads,
                )
                personalized = bool(personalized_count)
                if cold and personalized:
                    raise ValueError("Cold users cannot have trained factors.")
                try:
                    count = register_candidate_requests(
                        connection, ranks, self._timestamp
                    )
                    build_query_features(
                        connection,
                        "candidate_keys",
                        "final_candidate_predictors",
                        self._feature_config,
                    )
                    connection.execute(f"""
                        CREATE TEMP TABLE final_candidate_output AS
                        SELECT {columns(KEY_COLUMNS, "p")}, r.retrieval_rank,
                               {columns(FEATURE_COLUMNS, "p")}
                        FROM final_candidate_predictors p
                        JOIN candidate_requests r USING (userId, movieId, timestamp)
                    """).fetchall()
                    validate_feature_rows(
                        connection, "final_candidate_output", CANDIDATE_SCHEMA, count
                    )
                    require_same_keys(
                        connection, "candidate_requests", "final_candidate_output"
                    )
                    matrix, context = load_batch_matrix(connection, count)
                    if (
                        not np.all(context["userId"] == user_id)
                        or not np.all(context["cold_flag"] == int(cold))
                        or count != min(BUDGET, available)
                        or np.isin(context["movieId"], seen).any()
                        or np.any(
                            matrix[:, FEATURE_COLUMNS.index("movie_is_cold")] != 0
                        )
                    ):
                        raise ValueError(
                            "Serving candidate metadata or history differs."
                        )
                    with threadpool_limits(limits=self._threads):
                        raw = checked_vector(
                            self._ranker.predict(matrix),
                            count,
                            "ranker_score",
                            np.float64,
                        )
                    order, final_ranks, blend = score_frozen_policy(
                        context, raw, self._timestamp
                    )
                    output = []
                    for index, rank in zip(
                        order[:top_k], final_ranks[:top_k], strict=True
                    ):
                        movie = int(context["movieId"][index])
                        title, genres = self._movie_metadata[movie]
                        output.append(
                            Recommendation(
                                movie_id=movie,
                                title=title,
                                genres=genres,
                                rank=int(rank),
                                retrieval_rank=int(context["retrieval_rank"][index]),
                                score=float(blend[index]),
                                ranker_score=float(raw[index]),
                            )
                        )
                    recommendations = tuple(output)
                finally:
                    cleanup_batch(connection)
            return RecommendationResult(
                user_id=user_id,
                requested_top_k=top_k,
                candidate_count=count,
                user_is_cold=cold,
                training_seen_movies=n_seen,
                retrieval_personalized=personalized,
                retrieval_policy=POLICY,
                ranking_policy=SELECTED,
                query_timestamp=self._timestamp,
                recommendations=recommendations,
                elapsed_ms=round((perf_counter() - started) * 1000, 4),
            )


def verify_recommendation_parity(result, expected):
    """Use only previously scored, label-free candidate arrays as the oracle."""
    recommendations = result.recommendations
    if (
        len(recommendations) != len(expected["movieId"])
        or result.candidate_count != len(recommendations)
        or not np.all(expected["userId"] == result.user_id)
        or not np.all(expected["timestamp"] == result.query_timestamp)
        or not np.all(expected["user_is_cold"] == int(result.user_is_cold))
    ):
        raise ValueError("Serving parity query metadata differs.")
    for attr, column in (
        ("movie_id", "movieId"),
        ("retrieval_rank", "retrieval_rank"),
        ("rank", "recommendation_rank"),
    ):
        actual = [getattr(item, attr) for item in recommendations]
        if not np.array_equal(actual, expected[column]):
            raise ValueError(f"Serving parity ordering differs: {column}")
    raw = np.asarray([item.ranker_score for item in recommendations])
    final = np.asarray([item.score for item in recommendations])
    if not np.allclose(
        raw, expected["ranker_score"], rtol=1e-6, atol=1e-8
    ) or not np.allclose(final, expected["final_score"], rtol=0.0, atol=1e-12):
        raise ValueError("Serving parity scores differ.")
    return float(np.max(np.abs(raw - expected["ranker_score"])))


def smoke_reference_queries(directory, inventory, per_cohort=SMOKE_USERS_PER_COHORT):
    """Choose deterministic warm/cold cohorts without inspecting any outcomes."""
    if type(per_cohort) is not int or per_cohort < 1:
        raise ValueError("Invalid smoke cohort size.")
    cohorts = {0: [], 1: []}
    inspected = set()
    for entry in inventory:
        data = read_shard(directory, entry)
        users, starts, sizes = np.unique(
            data["userId"], return_index=True, return_counts=True
        )
        if np.any(data["userId"][1:] < data["userId"][:-1]):
            raise ValueError("Unordered smoke candidate shard.")
        for user, start, size in zip(users, starts, sizes, strict=True):
            user = int(user)
            if user in inspected:
                raise ValueError("Duplicate smoke query.")
            inspected.add(user)
            end = start + size
            cohort = int(data["user_is_cold"][start])
            if cohort not in cohorts or not np.all(
                data["user_is_cold"][start:end] == cohort
            ):
                raise ValueError("Invalid smoke cohort.")
            if len(cohorts[cohort]) < per_cohort:
                cohorts[cohort].append(
                    (
                        user,
                        {
                            name: values[start:end].copy()
                            for name, values in data.items()
                        },
                    )
                )
    if any(len(cases) != per_cohort for cases in cohorts.values()):
        raise ValueError("Insufficient warm or cold smoke queries.")
    return cohorts[0] + cohorts[1]


def run_smoke(engine, reports):
    """Measure single-query latency and parity; no validation or test labels read."""
    started = perf_counter()
    report_path = reports / "inference_smoke.json"
    if report_path.exists():
        raise FileExistsError("Inference smoke report already exists; preserve it.")
    prior_path = reports / "final_catalog_validation_smoke.json"
    if digest(prior_path) != engine.provenance["validation_smoke_report_sha256"]:
        raise ValueError("Prior validation smoke report changed since engine startup.")
    prior = read_json(prior_path)
    directory = resolve_path(prior["artifact_directory"])
    cases = smoke_reference_queries(directory, prior["artifact_shards"])
    timings = []
    max_difference = 0.0
    compared_rows = 0
    for user, expected in cases:
        result = engine.recommend(user, BUDGET)
        max_difference = max(
            max_difference, verify_recommendation_parity(result, expected)
        )
        timings.append(result.elapsed_ms)
        compared_rows += result.candidate_count
        print(
            f"User {user}: {'cold' if result.user_is_cold else 'warm'}; "
            f"{result.candidate_count} candidates; {result.elapsed_ms:.2f} ms; parity passed",
            flush=True,
        )
    first_user, _ = cases[0]
    full = engine.recommend(first_user, BUDGET)
    short = engine.recommend(first_user, DEFAULT_TOP_K)
    if short.recommendations != full.recommendations[:DEFAULT_TOP_K]:
        raise ValueError(
            "Top-K truncation or repeated inference changes frozen scores."
        )
    new_user = engine.provenance["max_training_user_id"] + 1
    validate_request(new_user, DEFAULT_TOP_K)
    cold = engine.recommend(new_user, DEFAULT_TOP_K)
    if (
        not cold.user_is_cold
        or cold.retrieval_personalized
        or cold.training_seen_movies
        or len(cold.recommendations) != DEFAULT_TOP_K
        or cold.candidate_count != BUDGET
    ):
        raise ValueError(
            "Unseen user did not receive the frozen popularity retrieval fallback."
        )
    report = {
        "status": "passed",
        "task": "local_frozen_recommendation_inference",
        "ranking_policy": SELECTED,
        "retrieval_policy": POLICY,
        "predictor_count": len(FEATURE_COLUMNS),
        "candidate_budget": BUDGET,
        "models_refit": False,
        "test_interactions_accessed": False,
        "validation_interactions_accessed": False,
        "reference_queries": len(cases),
        "warm_reference_queries": SMOKE_USERS_PER_COHORT,
        "cold_reference_queries": SMOKE_USERS_PER_COHORT,
        "reference_candidate_rows": compared_rows,
        "candidate_key_mismatches": 0,
        "recommendation_rank_mismatches": 0,
        "maximum_ranker_absolute_difference": max_difference,
        "repeated_query_and_top_k_parity": True,
        "synthetic_unseen_user_id": new_user,
        "unseen_user_fallback_passed": True,
        "latency_ms": {
            "minimum": round(float(np.min(timings)), 4),
            "median": round(float(np.median(timings)), 4),
            "p95": round(float(np.quantile(timings, 0.95)), 4),
            "maximum": round(float(np.max(timings)), 4),
            "observations": len(timings),
        },
        "latency_qualification": "sequential local inference; excludes engine startup and network",
        "startup_seconds": engine.provenance["startup_seconds"],
        "elapsed_seconds": round(perf_counter() - started, 4),
        "process_peak_memory_mib": round(peak_memory_mib(), 4),
        "provenance": engine.provenance,
    }
    write_report(report, report_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--user-id", type=int)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()
    if not args.smoke:
        validate_request(args.user_id, args.top_k)
    with RecommendationEngine.open() as engine:
        if args.smoke:
            reports = resolve_path(load_model_config()["reports"]["directory"])
            report = run_smoke(engine, reports)
        else:
            report = asdict(engine.recommend(args.user_id, args.top_k))
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
