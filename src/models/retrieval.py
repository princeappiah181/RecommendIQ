"""Training-only catalog retrieval with frozen chronological validation queries."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import duckdb
import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from src.evaluation.ranking_metrics import validate_cutoffs
from src.evaluation.retrieval_metrics import RetrievalAccumulator
from src.features.resources import peak_memory_mib
from src.models.baselines import matching_audit
from src.models.dataset import (
    CONTENT_SCHEMA,
    load_feature_manifest,
    load_model_config,
    quote_identifier,
    register_sample,
    register_source,
    validate_sampling,
)
from src.models.prepare import write_report
from src.utils.config import resolve_path

GENRE_COLUMNS = tuple(name for name, _ in CONTENT_SCHEMA[:19])
METHODS = ("popularity", "smoothed_movie_rate", "genre_cosine", "genre_quality_hybrid")


def load_retrieval_config(path: str | Path) -> dict[str, Any]:
    with resolve_path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)["retrieval"]
    if config.get("version") != "1.0.0":
        raise ValueError("Unsupported retrieval configuration version.")
    cutoffs = validate_cutoffs(tuple(config["cutoffs"]))
    if config["selection_cutoff"] not in cutoffs:
        raise ValueError("Selection cutoff must be included in retrieval cutoffs.")
    if not np.isfinite(config["smoothing"]) or config["smoothing"] <= 0:
        raise ValueError("Smoothing must be positive and finite.")
    if not 0 <= config["content_weight"] <= 1:
        raise ValueError("Content weight must be between zero and one.")
    return config


@dataclass(frozen=True)
class Catalog:
    movie_ids: np.ndarray
    counts: np.ndarray
    positive_counts: np.ndarray
    genres: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.movie_ids)
        if (
            n == 0
            or self.movie_ids.shape != (n,)
            or not np.issubdtype(self.movie_ids.dtype, np.integer)
            or np.any(np.diff(self.movie_ids) <= 0)
            or self.counts.shape != (n,)
            or self.positive_counts.shape != (n,)
            or self.genres.shape != (n, len(GENRE_COLUMNS))
            or not np.isfinite(self.counts).all()
            or not np.isfinite(self.positive_counts).all()
            or np.any(self.counts < 1)
            or np.any(self.positive_counts < 0)
            or np.any(self.positive_counts > self.counts)
            or not np.isin(self.genres, (0, 1)).all()
        ):
            raise ValueError("Invalid training catalog arrays.")

    def indices(self, movie_ids: np.ndarray) -> np.ndarray:
        positions = np.searchsorted(self.movie_ids, movie_ids)
        if np.any(positions == len(self.movie_ids)) or not np.array_equal(
            self.movie_ids[positions], movie_ids
        ):
            raise ValueError("User history contains a movie outside the catalog.")
        return positions


def top_k(scores: np.ndarray, movie_ids: np.ndarray, k: int) -> np.ndarray:
    """Exact deterministic top-K; break cutoff ties by ascending movie ID."""
    if scores.shape != movie_ids.shape or scores.ndim != 1 or k < 1:
        raise ValueError("Invalid top-K inputs.")
    if np.isnan(scores).any() or np.isposinf(scores).any():
        raise ValueError("Scores must be finite or negative infinity for exclusions.")
    eligible = np.flatnonzero(np.isfinite(scores))
    if eligible.size > k:
        values = scores[eligible]
        threshold = np.partition(values, -k)[-k]
        better = eligible[values > threshold]
        tied = eligible[values == threshold]
        tie_order = np.argsort(movie_ids[tied], kind="stable")
        eligible = np.concatenate((better, tied[tie_order[: k - len(better)]]))
    order = np.lexsort((movie_ids[eligible], -scores[eligible]))
    return movie_ids[eligible[order]]


class CandidateGenerator:
    """Candidate scores use no held-out interactions or user labels."""

    def __init__(
        self, catalog: Catalog, smoothing: float, content_weight: float
    ) -> None:
        if not np.isfinite(smoothing) or smoothing <= 0 or not 0 <= content_weight <= 1:
            raise ValueError("Invalid retrieval scoring settings.")
        self.catalog = catalog
        self.content_weight = content_weight
        prior = catalog.positive_counts.sum() / catalog.counts.sum()
        self.quality = (catalog.positive_counts + smoothing * prior) / (
            catalog.counts + smoothing
        )
        self.popularity_order = np.lexsort((catalog.movie_ids, -catalog.counts))
        self.quality_order = np.lexsort((catalog.movie_ids, -self.quality))
        genres = np.asarray(catalog.genres, dtype=np.float32)
        norm = np.linalg.norm(genres, axis=1, keepdims=True)
        self.normalized_genres = np.divide(
            genres, norm, out=np.zeros_like(genres), where=norm > 0
        )

    def recommend(
        self, seen_movie_ids: np.ndarray, liked_movie_ids: np.ndarray, k: int
    ) -> tuple[dict[str, np.ndarray], bool]:
        """Exclude all seen items; fall back to popularity when no genre profile exists."""
        if k < 1 or seen_movie_ids.ndim != 1 or liked_movie_ids.ndim != 1:
            raise ValueError("Invalid history or candidate cutoff.")
        if not np.isin(liked_movie_ids, seen_movie_ids).all():
            raise ValueError(
                "Liked training movies must be in the user's seen history."
            )
        seen = self.catalog.indices(seen_movie_ids)
        liked = self.catalog.indices(liked_movie_ids)
        available = np.ones(len(self.catalog.movie_ids), dtype=bool)
        available[seen] = False
        movie_ids = self.catalog.movie_ids
        popularity = movie_ids[
            self.popularity_order[available[self.popularity_order]][:k]
        ]
        quality = movie_ids[self.quality_order[available[self.quality_order]][:k]]
        profile = self.normalized_genres[liked].sum(axis=0)
        magnitude = np.linalg.norm(profile)
        if magnitude == 0:
            cosine_items = hybrid_items = popularity.copy()
        else:
            similarity = np.clip(self.normalized_genres @ (profile / magnitude), 0, 1)
            hybrid = (
                self.content_weight * similarity
                + (1 - self.content_weight) * self.quality
            )
            similarity[~available] = -np.inf
            hybrid[~available] = -np.inf
            cosine_items = top_k(similarity, movie_ids, k)
            hybrid_items = top_k(hybrid, movie_ids, k)
        return dict(
            zip(METHODS, (popularity, quality, cosine_items, hybrid_items), strict=True)
        ), bool(magnitude > 0)


def load_catalog(connection: duckdb.DuckDBPyConnection, source: str) -> Catalog:
    """Build full-training movie inventory and verify genre stability."""
    columns = ", ".join(
        f"MIN({quote_identifier(name)}) AS {quote_identifier(name)}, "
        f"MAX({quote_identifier(name)}) AS {quote_identifier(name + '_max')}"
        for name in GENRE_COLUMNS
    )
    result = connection.execute(f"""
        SELECT movieId, COUNT(*) AS cnt, CAST(SUM(liked) AS BIGINT) AS positives, {columns}
        FROM {quote_identifier(source)} GROUP BY movieId ORDER BY movieId
    """).fetchnumpy()
    if any(
        not np.array_equal(result[name], result[name + "_max"])
        for name in GENRE_COLUMNS
    ):
        raise ValueError(
            "Training catalog genre indicators vary across movie interactions."
        )
    return Catalog(
        np.asarray(result["movieId"]),
        np.asarray(result["cnt"]),
        np.asarray(result["positives"]),
        np.column_stack([result[name] for name in GENRE_COLUMNS]),
    )


def grouped_history(values: dict[str, Any]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Map each user to unique movies and corresponding latest liked labels."""
    users = np.asarray(values["userId"])
    movies = np.asarray(values["movieId"])
    liked = np.asarray(values["liked"])
    if (
        not (users.shape == movies.shape == liked.shape)
        or not np.isin(liked, (0, 1)).all()
    ):
        raise ValueError("Invalid grouped interaction labels.")
    if not len(users):
        return {}
    if np.any(users[1:] < users[:-1]) or np.any(
        (users[1:] == users[:-1]) & (movies[1:] <= movies[:-1])
    ):
        raise ValueError("Expected ordered unique user-movie pairs.")
    ids, starts, counts = np.unique(users, return_index=True, return_counts=True)
    return {
        int(user): (movies[start : start + count], liked[start : start + count])
        for user, start, count in zip(ids, starts, counts, strict=True)
    }


def evaluate_retrieval(
    models: dict[str, Any], settings: dict[str, Any], percentage: int
) -> dict[str, Any]:
    started = perf_counter()
    seed = models["sampling"]["seed"]
    validate_sampling(percentage, seed)
    cutoffs = validate_cutoffs(tuple(settings["cutoffs"]))
    root = resolve_path(models["dataset"]["run_directory"])
    manifest = load_feature_manifest(root, models["dataset"]["expected_rows"])
    manifest_hash = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    report_root = resolve_path(models["reports"]["directory"])
    audit_path, audit = matching_audit(report_root, percentage, seed, manifest_hash)
    with duckdb.connect(
        config={
            "threads": models["resources"]["threads"],
            "memory_limit": models["resources"]["memory_limit"],
        }
    ) as connection:
        train = register_source(connection, root, manifest, "train")
        register_source(connection, root, manifest, "validation")
        validation = register_sample(connection, "validation", percentage, seed)
        train_max = connection.execute(
            f"SELECT MAX(timestamp) FROM {train}"
        ).fetchone()[0]
        validation_min = connection.execute(
            f"SELECT MIN(timestamp) FROM {validation}"
        ).fetchone()[0]
        if train_max is None or validation_min is None or train_max >= validation_min:
            raise ValueError("Training must end strictly before validation queries.")
        print("Building full-training movie catalog...", flush=True)
        catalog = load_catalog(connection, train)
        if int(catalog.counts.sum()) != models["dataset"]["expected_rows"]["train"]:
            raise ValueError(
                "Training catalog count differs from the feature manifest."
            )
        connection.execute(f"""
            CREATE TEMP TABLE retrieval_query_users AS
            SELECT DISTINCT userId FROM {validation}
        """)
        print("Reading training histories for validation query users...", flush=True)
        train_values = connection.execute(f"""
            SELECT t.userId, t.movieId, ARG_MAX(t.liked, t.timestamp) AS liked
            FROM {train} t JOIN retrieval_query_users q ON t.userId = q.userId
            GROUP BY t.userId, t.movieId ORDER BY t.userId, t.movieId
        """).fetchnumpy()
        # Latest observed rating per held-out user/movie is evaluation truth only.
        validation_values = connection.execute(f"""
            SELECT userId, movieId, ARG_MAX(liked, timestamp) AS liked, COUNT(*) AS cnt
            FROM {validation} GROUP BY userId, movieId ORDER BY userId, movieId
        """).fetchnumpy()
    validation_rows = int(np.asarray(validation_values["cnt"]).sum())
    expected = audit["partitions"]["validation"]
    history = grouped_history(train_values)
    truth = grouped_history(validation_values)
    if (
        validation_rows != expected["sample_rows"]
        or len(truth) != expected["sample_users"]
    ):
        raise ValueError("Validation query sample differs from the audit.")
    read_seconds = perf_counter() - started

    generator = CandidateGenerator(
        catalog, settings["smoothing"], settings["content_weight"]
    )
    accumulators = {
        name: RetrievalAccumulator(cutoffs, catalog.movie_ids) for name in METHODS
    }
    seen_positive_pairs = 0
    profile_users = 0
    empty = np.array([], dtype=catalog.movie_ids.dtype)
    known_catalog = set(map(int, catalog.movie_ids))
    print(f"Retrieving candidates for {len(truth):,} users...", flush=True)
    with threadpool_limits(limits=models["resources"]["threads"]):
        for user, (movies, targets) in truth.items():
            seen, labels = history.get(user, (empty, empty))
            # Retrieval itself sees only training history and the catalog.
            predictions, has_profile = generator.recommend(
                seen, seen[labels == 1], max(cutoffs)
            )
            profile_users += int(has_profile)
            seen_set = set(map(int, seen))
            positives = set(map(int, movies[targets == 1]))
            novel = positives - seen_set
            seen_positive_pairs += len(positives & seen_set)
            known = novel & known_catalog
            for name, recommendations in predictions.items():
                accumulators[name].update(
                    recommendations, known, novel, seen=seen_set, cold=not len(seen)
                )
    results = {name: accumulator.report() for name, accumulator in accumulators.items()}
    cutoff = str(settings["selection_cutoff"])
    if not results["popularity"]["known_positive_eligible_users"]["all"]:
        raise ValueError(
            "No validation users have novel, reachable observed positives."
        )
    best = max(
        METHODS, key=lambda name: results[name]["metrics"][cutoff]["recall_known_macro"]
    )
    return {
        "status": "passed",
        "task": "candidate_retrieval",
        "evaluation_partition": "validation",
        "test_evaluated": False,
        "evaluation_scope": "frozen training-cutoff catalog retrieval of novel observed positives",
        "candidate_catalog_scope": "movies with at least one full-training interaction",
        "genre_metadata_limitation": "static MovieLens genres, not historically versioned",
        "query_scope": "sampled validation user IDs; no validation labels used for candidate generation",
        "positive_definition": "latest observed validation rating liked=1; exclude any train-seen movie",
        "unobserved_items": "unjudged, not assumed negative",
        "feature_manifest_sha256": manifest_hash,
        "dataset_audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        "duckdb_version": duckdb.__version__,
        "seed": seed,
        "sample_percentage": percentage,
        "validation_rows": validation_rows,
        "validation_unique_pairs": len(validation_values["liked"]),
        "query_users": len(truth),
        "profile_query_users": profile_users,
        "training_catalog_movies": len(catalog.movie_ids),
        "training_interactions": int(catalog.counts.sum()),
        "train_max_timestamp": int(train_max),
        "sample_validation_min_timestamp": int(validation_min),
        "excluded_train_seen_positive_pairs": seen_positive_pairs,
        "cutoffs": list(cutoffs),
        "smoothing": settings["smoothing"],
        "content_weight": settings["content_weight"],
        "selection_metric": f"recall_known_macro@{cutoff}",
        "best_validation_method": best,
        "methods": results,
        "data_preparation_seconds": round(read_seconds, 4),
        "elapsed_seconds": round(perf_counter() - started, 4),
        "process_peak_memory_mib": round(peak_memory_mib(), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--retrieval-config", default="configs/retrieval.yaml")
    parser.add_argument("--sample-percentage", type=int, default=10)
    args = parser.parse_args()
    models = load_model_config(args.config)
    settings = load_retrieval_config(args.retrieval_config)
    validate_sampling(args.sample_percentage, models["sampling"]["seed"])
    output = (
        resolve_path(models["reports"]["directory"])
        / f"retrieval_baselines_{args.sample_percentage:03d}pct.json"
    )
    if output.exists():
        raise FileExistsError(f"Report already exists: {output}")
    report = evaluate_retrieval(models, settings, args.sample_percentage)
    write_report(report, output)
    first = report["methods"]["popularity"]
    print(f"Training catalog: {report['training_catalog_movies']:,} movies")
    print(
        f"Query users: {report['query_users']:,} (cold: {first['cold_query_users']:,})"
    )
    print(f"Users with genre profiles: {report['profile_query_users']:,}")
    print(
        f"Reachable novel positives: {first['known_novel_positive_pairs']:,} / {first['all_novel_positive_pairs']:,}"
    )
    print(f"Eligible known-positive users: {first['known_positive_eligible_users']}")
    print(
        f"Excluded training-seen positive pairs: {report['excluded_train_seen_positive_pairs']:,}"
    )

    def fmt(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.5f}"

    for k in report["cutoffs"]:
        print(f"\nCATALOG RETRIEVAL @ {k}")
        print(
            f"{'Method':25s} {'Recall known':>12s} {'Recall all':>12s} {'Warm':>10s} {'Cold':>10s} {'Coverage':>10s}"
        )
        for name, info in report["methods"].items():
            metrics = info["metrics"][str(k)]
            print(
                f"{name:25s} "
                + " ".join(
                    fmt(metrics[key]).rjust(width)
                    for key, width in (
                        ("recall_known_macro", 12),
                        ("recall_all_novel_macro", 12),
                        ("warm_recall_known", 10),
                        ("cold_recall_known", 10),
                        ("catalog_coverage", 10),
                    )
                )
            )
    print(
        json.dumps(
            {
                "status": report["status"],
                "best_validation_method": report["best_validation_method"],
                "selection_metric": report["selection_metric"],
                "elapsed_seconds": report["elapsed_seconds"],
                "process_peak_memory_mib": report["process_peak_memory_mib"],
                "report": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
