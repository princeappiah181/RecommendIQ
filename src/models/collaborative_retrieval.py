"""Sparse, training-only implicit-positive SVD retrieval and validation benchmark."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import duckdb
import numpy as np
import scipy
import sklearn
import yaml
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits

from src.evaluation.ranking_metrics import validate_cutoffs
from src.evaluation.retrieval_metrics import RetrievalAccumulator
from src.features.resources import peak_memory_mib
from src.models.baselines import matching_audit
from src.models.dataset import (
    load_feature_manifest,
    load_model_config,
    quote_identifier,
    register_sample,
    register_source,
    validate_sampling,
)
from src.models.prepare import write_report
from src.models.retrieval import (
    Catalog,
    grouped_history,
    load_catalog,
    load_retrieval_config,
    top_k,
)
from src.utils.config import resolve_path

METHODS = ("popularity", "svd_dot", "svd_cosine")


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_collaborative_config(path: str | Path) -> dict[str, Any]:
    with resolve_path(path).open(encoding="utf-8") as file:
        settings = yaml.safe_load(file)["collaborative"]
    if settings.get("version") != "1.0.0":
        raise ValueError("Unsupported collaborative configuration version.")
    for key, lower, upper in (
        ("n_components", 1, 256),
        ("n_iter", 1, 20),
        ("bootstrap_repetitions", 100, 10000),
    ):
        value = settings[key]
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"Invalid collaborative configuration: {key}")
    run = settings["artifacts"]["run_name"]
    if (
        not isinstance(run, str)
        or not run
        or not all(c.isalnum() or c in "_-" for c in run)
    ):
        raise ValueError("Expected a safe artifact run name.")
    return settings


def positive_pairs(
    connection: duckdb.DuckDBPyConnection, source: str
) -> dict[str, Any]:
    """Keep only the latest training rating of each user/movie if it is liked."""
    return connection.execute(f"""
        SELECT userId, movieId
        FROM {quote_identifier(source)}
        GROUP BY userId, movieId
        HAVING ARG_MAX(liked, timestamp) = 1
        ORDER BY userId, movieId
    """).fetchnumpy()


def build_positive_matrix(
    catalog: Catalog, user_ids: np.ndarray, movie_ids: np.ndarray
) -> tuple[np.ndarray, csr_matrix, np.ndarray]:
    """Build binary CSR directly from sorted unique positive pairs; never densify."""
    users = np.asarray(user_ids)
    movies = np.asarray(movie_ids)
    if (
        users.ndim != 1
        or not users.size
        or users.shape != movies.shape
        or not np.issubdtype(users.dtype, np.integer)
        or not np.issubdtype(movies.dtype, np.integer)
        or np.any(users[1:] < users[:-1])
        or np.any((users[1:] == users[:-1]) & (movies[1:] <= movies[:-1]))
    ):
        raise ValueError("Positive pairs must be nonempty, sorted and unique.")
    unique, counts = np.unique(users, return_counts=True)
    indices = catalog.indices(movies).astype(np.int32, copy=False)
    indptr = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    matrix = csr_matrix(
        (np.ones(len(users), dtype=np.float32), indices, indptr),
        shape=(len(unique), len(catalog.movie_ids)),
    )
    if matrix.nnz != len(users) or not matrix.has_sorted_indices:
        raise ValueError("CSR construction failed to conserve unique positive pairs.")
    support = np.bincount(indices, minlength=len(catalog.movie_ids)).astype(np.int64)
    return unique, matrix, support


@dataclass(frozen=True)
class LatentFactors:
    user_ids: np.ndarray
    movie_ids: np.ndarray
    user_vectors: np.ndarray
    movie_vectors: np.ndarray
    item_support: np.ndarray
    singular_values: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.user_ids.ndim != 1
            or not self.user_ids.size
            or self.movie_ids.ndim != 1
            or not self.movie_ids.size
            or not np.issubdtype(self.user_ids.dtype, np.integer)
            or not np.issubdtype(self.movie_ids.dtype, np.integer)
            or np.any(np.diff(self.user_ids) <= 0)
            or np.any(np.diff(self.movie_ids) <= 0)
            or self.singular_values.ndim != 1
            or not self.singular_values.size
            or self.user_vectors.shape
            != (len(self.user_ids), len(self.singular_values))
            or self.movie_vectors.shape
            != (len(self.movie_ids), len(self.singular_values))
            or self.item_support.shape != self.movie_ids.shape
            or not np.issubdtype(self.item_support.dtype, np.integer)
            or np.any(self.item_support < 0)
            or not np.isfinite(self.user_vectors).all()
            or not np.isfinite(self.movie_vectors).all()
            or not np.isfinite(self.singular_values).all()
            or np.any(self.singular_values < 0)
        ):
            raise ValueError("Invalid collaborative factor arrays.")

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "user_ids": self.user_ids,
            "movie_ids": self.movie_ids,
            "user_vectors": self.user_vectors,
            "movie_vectors": self.movie_vectors,
            "item_support": self.item_support,
            "singular_values": self.singular_values,
        }

    @classmethod
    def read(cls, path: Path) -> "LatentFactors":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                **{
                    key: data[key]
                    for key in (
                        "user_ids",
                        "movie_ids",
                        "user_vectors",
                        "movie_vectors",
                        "item_support",
                        "singular_values",
                    )
                }
            )


def fit_factors(
    catalog: Catalog,
    users: np.ndarray,
    matrix: csr_matrix,
    support: np.ndarray,
    components: int,
    iterations: int,
    seed: int,
    threads: int,
) -> tuple[LatentFactors, dict[str, Any]]:
    """Factorize sparse positive interaction indicators using randomized SVD."""
    if not 1 <= components < min(matrix.shape) or iterations < 1 or threads < 1:
        raise ValueError("SVD rank must be smaller than both matrix dimensions.")
    if (
        matrix.shape != (len(users), len(catalog.movie_ids))
        or support.sum() != matrix.nnz
    ):
        raise ValueError("Matrix dimensions or support counts differ from catalog.")
    estimator = TruncatedSVD(
        n_components=components,
        n_iter=iterations,
        algorithm="randomized",
        random_state=seed,
    )
    started = perf_counter()
    with threadpool_limits(limits=threads):
        user_vectors = estimator.fit_transform(matrix)
    factors = LatentFactors(
        users,
        catalog.movie_ids,
        np.ascontiguousarray(user_vectors, dtype=np.float32),
        np.ascontiguousarray(estimator.components_.T, dtype=np.float32),
        support,
        np.asarray(estimator.singular_values_, dtype=np.float32),
    )
    explained = float(np.nansum(estimator.explained_variance_ratio_))
    return factors, {
        "matrix_shape": list(matrix.shape),
        "positive_pairs": int(matrix.nnz),
        "matrix_density": float(matrix.nnz / (matrix.shape[0] * matrix.shape[1])),
        "csr_memory_mib": (
            matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
        )
        / 1024**2,
        "embedding_memory_mib": sum(array.nbytes for array in factors.arrays().values())
        / 1024**2,
        "movies_with_positive_support": int(np.count_nonzero(support)),
        "explained_variance_ratio_sum": explained,
        "fit_seconds": round(perf_counter() - started, 4),
    }


def fit_or_load(
    connection: duckdb.DuckDBPyConnection,
    train: str,
    catalog: Catalog,
    settings: dict[str, Any],
    metadata: dict[str, Any],
    threads: int,
) -> tuple[LatentFactors, dict[str, Any], Path, bool]:
    """Publish one immutable full-training artifact, reuse only on exact provenance."""
    root = resolve_path(settings["artifacts"]["directory"])
    root.mkdir(parents=True, exist_ok=True)
    destination = root / settings["artifacts"]["run_name"]
    contract = {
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
        **metadata,
    }
    if destination.exists():
        report = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        if any(report.get(key) != value for key, value in contract.items()):
            raise ValueError(
                "Existing collaborative artifact differs from training contract."
            )
        path = destination / "factors.npz"
        if digest(path) != report["artifact_sha256"]:
            raise ValueError("Collaborative factor checksum differs.")
        factors = LatentFactors.read(path)
        if (
            not np.array_equal(factors.movie_ids, catalog.movie_ids)
            or factors.singular_values.size != settings["n_components"]
            or [len(factors.user_ids), len(factors.movie_ids)] != report["matrix_shape"]
            or int(factors.item_support.sum()) != report["positive_pairs"]
        ):
            raise ValueError(
                "Stored factor inventory differs from the full-training catalog."
            )
        print("Reusing verified full-training SVD factors.", flush=True)
        return factors, report, destination, True

    print("Extracting full-training positive user-movie pairs...", flush=True)
    values = positive_pairs(connection, train)
    users, matrix, support = build_positive_matrix(
        catalog, values["userId"], values["movieId"]
    )
    del values
    print(
        f"Fitting sparse SVD: {matrix.shape[0]:,} users x {matrix.shape[1]:,} movies; {matrix.nnz:,} positive pairs...",
        flush=True,
    )
    factors, fit_report = fit_factors(
        catalog,
        users,
        matrix,
        support,
        settings["n_components"],
        settings["n_iter"],
        metadata["seed"],
        threads,
    )
    del matrix
    with TemporaryDirectory(prefix=".svd_", dir=root) as staging:
        pending = Path(staging) / "artifact"
        pending.mkdir()
        path = pending / "factors.npz"
        np.savez(path, **factors.arrays())
        report = {
            **contract,
            **fit_report,
            "artifact": path.name,
            "artifact_sha256": digest(path),
            "artifact_size_mib": path.stat().st_size / 1024**2,
            "process_peak_memory_mib": round(peak_memory_mib(), 4),
        }
        write_report(report, pending / "manifest.json")
        if destination.exists():
            raise FileExistsError(
                f"Collaborative artifact already exists: {destination}"
            )
        pending.rename(destination)
    return factors, report, destination, False


class CollaborativeGenerator:
    """Score one catalog at a time; never form a dense user-by-movie matrix."""

    def __init__(self, catalog: Catalog, factors: LatentFactors) -> None:
        if not np.array_equal(catalog.movie_ids, factors.movie_ids):
            raise ValueError("Factor movie order differs from training catalog.")
        self.catalog = catalog
        self.factors = factors
        self.order = np.lexsort((catalog.movie_ids, -catalog.counts))
        norms = np.linalg.norm(factors.movie_vectors, axis=1)
        self.supported = (factors.item_support > 0) & (norms > 0)
        self.normalized_items = np.divide(
            factors.movie_vectors,
            norms[:, None],
            out=np.zeros_like(factors.movie_vectors),
            where=norms[:, None] > 0,
        )

    @staticmethod
    def fill(top: np.ndarray, popularity: np.ndarray, k: int) -> np.ndarray:
        if len(top) >= k:
            return top[:k]
        remaining = popularity[~np.isin(popularity, top)][: k - len(top)]
        return np.concatenate((top, remaining))

    def recommend(
        self, user_id: int, seen: np.ndarray, k: int
    ) -> tuple[dict[str, np.ndarray], bool]:
        if k < 1 or seen.ndim != 1:
            raise ValueError("Invalid query history or cutoff.")
        available = np.ones(len(self.catalog.movie_ids), dtype=bool)
        available[self.catalog.indices(seen)] = False
        popularity = self.catalog.movie_ids[self.order[available[self.order]][:k]]
        index = np.searchsorted(self.factors.user_ids, user_id)
        if (
            index == len(self.factors.user_ids)
            or self.factors.user_ids[index] != user_id
        ):
            return dict.fromkeys(METHODS, popularity), False
        if not len(seen):
            raise ValueError("A factorized user must have positive training history.")
        user = self.factors.user_vectors[index]
        norm = np.linalg.norm(user)
        if norm == 0:
            return dict.fromkeys(METHODS, popularity), False
        mask = available & self.supported
        raw = self.factors.movie_vectors @ user
        cosine = self.normalized_items @ (user / norm)
        raw[~mask] = -np.inf
        cosine[~mask] = -np.inf
        return {
            "popularity": popularity,
            "svd_dot": self.fill(top_k(raw, self.catalog.movie_ids, k), popularity, k),
            "svd_cosine": self.fill(
                top_k(cosine, self.catalog.movie_ids, k), popularity, k
            ),
        }, True


def paired_recall(
    reference: list[float], candidate: list[float], repetitions: int, seed: int
) -> dict[str, Any]:
    """Paired eligible-user bootstrap; conditional on the fitted factors."""
    first = np.asarray(reference, dtype=float)
    second = np.asarray(candidate, dtype=float)
    if first.shape != second.shape or first.ndim != 1 or repetitions < 100:
        raise ValueError("Invalid paired recall sample.")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Paired recall values must be finite.")
    if not len(first):
        return {"users": 0, "delta": None, "ci95_lower": None, "ci95_upper": None}
    difference = second - first
    if len(difference) < 2:
        return {
            "users": 1,
            "delta": float(difference.mean()),
            "ci95_lower": None,
            "ci95_upper": None,
        }
    rng = np.random.default_rng(seed)
    samples = np.empty(repetitions)
    batch = min(128, max(1, 1_000_000 // len(difference)))
    for start in range(0, repetitions, batch):
        end = min(start + batch, repetitions)
        indices = rng.integers(0, len(difference), size=(end - start, len(difference)))
        samples[start:end] = difference[indices].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "users": len(difference),
        "delta": float(difference.mean()),
        "ci95_lower": float(low),
        "ci95_upper": float(high),
        "repetitions": repetitions,
        "seed": seed,
        "direction": "candidate_minus_popularity",
    }


def verify_baseline(baseline: dict[str, Any], expected: dict[str, Any]) -> None:
    if (
        baseline.get("status") != "passed"
        or baseline.get("test_evaluated") is not False
        or baseline.get("evaluation_partition") != "validation"
        or any(baseline.get(key) != value for key, value in expected.items())
    ):
        raise ValueError(
            "Retrieval baseline report differs from requested evaluation contract."
        )


def run(
    config: dict[str, Any],
    retrieval: dict[str, Any],
    settings: dict[str, Any],
    percentage: int,
) -> dict[str, Any]:
    started = perf_counter()
    seed = config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    cutoffs = validate_cutoffs(tuple(retrieval["cutoffs"]))
    cutoff = retrieval["selection_cutoff"]
    root = resolve_path(config["dataset"]["run_directory"])
    manifest = load_feature_manifest(root, config["dataset"]["expected_rows"])
    feature_hash = digest(root / "manifest.json")
    report_root = resolve_path(config["reports"]["directory"])
    audit_path, audit = matching_audit(report_root, percentage, seed, feature_hash)
    baseline_path = report_root / f"retrieval_baselines_{percentage:03d}pct.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    validation_metadata = {
        "sample_percentage": percentage,
        "seed": seed,
        "feature_manifest_sha256": feature_hash,
        "dataset_audit_sha256": digest(audit_path),
        "duckdb_version": duckdb.__version__,
        "cutoffs": list(cutoffs),
        "selection_metric": f"recall_known_macro@{cutoff}",
    }
    verify_baseline(baseline, validation_metadata)
    threads = config["resources"]["threads"]
    with duckdb.connect(
        config={"threads": threads, "memory_limit": config["resources"]["memory_limit"]}
    ) as connection:
        train = register_source(connection, root, manifest, "train")
        print("Building full-training catalog...", flush=True)
        catalog = load_catalog(connection, train)
        train_rows = int(catalog.counts.sum())
        if train_rows != config["dataset"]["expected_rows"]["train"]:
            raise ValueError("Full training inventory differs from manifest.")
        train_max = connection.execute(
            f"SELECT MAX(timestamp) FROM {train}"
        ).fetchone()[0]
        metadata = {
            "feature_manifest_sha256": feature_hash,
            "seed": seed,
            "training_rows": train_rows,
            "train_max_timestamp": int(train_max),
            "training_catalog_movies": len(catalog.movie_ids),
        }
        factors, fit_report, artifact_dir, reused = fit_or_load(
            connection, train, catalog, settings, metadata, threads
        )
        # Training has finished before the validation partition is registered.
        register_source(connection, root, manifest, "validation")
        validation = register_sample(connection, "validation", percentage, seed)
        validation_min = connection.execute(
            f"SELECT MIN(timestamp) FROM {validation}"
        ).fetchone()[0]
        if validation_min is None or train_max >= validation_min:
            raise ValueError("Training must end strictly before validation queries.")
        connection.execute(
            f"CREATE TEMP TABLE collaborative_users AS SELECT DISTINCT userId FROM {validation}"
        )
        rows = connection.execute(f"""
            SELECT t.userId, t.movieId, ARG_MAX(t.liked, t.timestamp) AS liked
            FROM {train} t JOIN collaborative_users q ON t.userId = q.userId
            GROUP BY t.userId, t.movieId ORDER BY t.userId, t.movieId
        """).fetchnumpy()
        val = connection.execute(f"""
            SELECT userId, movieId, ARG_MAX(liked, timestamp) AS liked, COUNT(*) AS cnt
            FROM {validation} GROUP BY userId, movieId ORDER BY userId, movieId
        """).fetchnumpy()
    history = grouped_history(rows)
    truth = grouped_history(val)
    validation_rows = int(np.asarray(val["cnt"]).sum())
    expected = audit["partitions"]["validation"]
    if (
        validation_rows != expected["sample_rows"]
        or len(truth) != expected["sample_users"]
    ):
        raise ValueError("Validation user queries differ from the audit.")
    verify_baseline(
        baseline,
        {
            "validation_rows": validation_rows,
            "validation_unique_pairs": len(val["liked"]),
            "query_users": len(truth),
            "train_max_timestamp": int(train_max),
            "sample_validation_min_timestamp": int(validation_min),
            "training_interactions": train_rows,
            "training_catalog_movies": len(catalog.movie_ids),
        },
    )
    generator = CollaborativeGenerator(catalog, factors)
    accumulators = {
        name: RetrievalAccumulator(cutoffs, catalog.movie_ids) for name in METHODS
    }
    vectors = {name: [] for name in METHODS}
    warm = []
    empty = np.array([], dtype=catalog.movie_ids.dtype)
    known_catalog = set(map(int, catalog.movie_ids))
    personalized_users = excluded_positive = 0
    retrieval_started = perf_counter()
    print(
        f"Retrieving collaborative candidates for {len(truth):,} users...", flush=True
    )
    with threadpool_limits(limits=threads):
        for user, (movies, targets) in truth.items():
            seen, labels = history.get(user, (empty, empty))
            predictions, personalized = generator.recommend(user, seen, max(cutoffs))
            factor_index = np.searchsorted(factors.user_ids, user)
            factor_exists = (
                factor_index < len(factors.user_ids)
                and factors.user_ids[factor_index] == user
            )
            if bool(np.any(labels == 1)) != bool(factor_exists):
                raise ValueError(
                    "Saved positive user inventory differs from training history."
                )
            personalized_users += int(personalized)
            seen_set = set(map(int, seen))
            positives = set(map(int, movies[targets == 1]))
            novel = positives - seen_set
            excluded_positive += len(positives & seen_set)
            known = novel & known_catalog
            if known:
                warm.append(bool(len(seen)))
            for name, recommendations in predictions.items():
                accumulators[name].update(
                    recommendations, known, novel, seen=seen_set, cold=not len(seen)
                )
                if known:
                    vectors[name].append(
                        len(known.intersection(recommendations[:cutoff])) / len(known)
                    )
    results = {name: accumulator.report() for name, accumulator in accumulators.items()}
    if (
        results["popularity"] != baseline["methods"]["popularity"]
        or excluded_positive != baseline["excluded_train_seen_positive_pairs"]
    ):
        raise ValueError(
            "Popularity baseline could not be exactly reproduced on the matched cohort."
        )
    warm_mask = np.array(warm, dtype=bool)
    comparisons = {}
    for name in METHODS[1:]:
        comparisons[name] = {
            "all_users": paired_recall(
                vectors["popularity"],
                vectors[name],
                settings["bootstrap_repetitions"],
                seed,
            ),
            "warm_users": paired_recall(
                np.asarray(vectors["popularity"])[warm_mask].tolist(),
                np.asarray(vectors[name])[warm_mask].tolist(),
                settings["bootstrap_repetitions"],
                seed,
            ),
        }
    chosen = max(
        METHODS,
        key=lambda name: results[name]["metrics"][str(cutoff)]["recall_known_macro"],
    )
    return {
        **validation_metadata,
        "status": "passed",
        "task": "collaborative_retrieval",
        "evaluation_partition": "validation",
        "test_evaluated": False,
        "evaluation_scope": baseline["evaluation_scope"],
        "positive_definition": baseline["positive_definition"],
        "unobserved_items": "unjudged; SVD models implicit positive indicators, not explicit dislikes",
        "validation_rows": validation_rows,
        "query_users": len(truth),
        "personalized_query_users": personalized_users,
        "popularity_fallback_users": len(truth) - personalized_users,
        "training_catalog_movies": len(catalog.movie_ids),
        "training_interactions": train_rows,
        "train_max_timestamp": int(train_max),
        "sample_validation_min_timestamp": int(validation_min),
        "baseline_report_sha256": digest(baseline_path),
        "artifact_reused": reused,
        "artifact_directory": str(artifact_dir),
        "artifact_manifest_sha256": digest(artifact_dir / "manifest.json"),
        "factor_artifact_sha256": fit_report["artifact_sha256"],
        "factor_training": fit_report,
        "methods": results,
        "paired_recall_vs_popularity": comparisons,
        "best_validation_method": chosen,
        "retrieval_seconds": round(perf_counter() - retrieval_started, 4),
        "elapsed_seconds": round(perf_counter() - started, 4),
        "process_peak_memory_mib": round(peak_memory_mib(), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--retrieval-config", default="configs/retrieval.yaml")
    parser.add_argument("--collaborative-config", default="configs/collaborative.yaml")
    parser.add_argument("--sample-percentage", type=int, default=10)
    args = parser.parse_args()
    config = load_model_config(args.config)
    retrieval = load_retrieval_config(args.retrieval_config)
    settings = load_collaborative_config(args.collaborative_config)
    validate_sampling(args.sample_percentage, config["sampling"]["seed"])
    path = (
        resolve_path(config["reports"]["directory"])
        / f"collaborative_retrieval_{args.sample_percentage:03d}pct.json"
    )
    if path.exists():
        raise FileExistsError(f"Report already exists: {path}")
    report = run(config, retrieval, settings, args.sample_percentage)
    write_report(report, path)
    print(json.dumps(report["factor_training"], indent=2))
    print(
        f"Personalized queries: {report['personalized_query_users']:,}; popularity fallbacks: {report['popularity_fallback_users']:,}"
    )

    def fmt(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.5f}"

    for k in report["cutoffs"]:
        print(f"\nCOLLABORATIVE RETRIEVAL @ {k}")
        print(
            f"{'Method':18s} {'Recall known':>12s} {'Recall all':>12s} {'Warm':>10s} {'Cold':>10s} {'Coverage':>10s}"
        )
        for name, info in report["methods"].items():
            metrics = info["metrics"][str(k)]
            print(
                f"{name:18s} "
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
    print("\nPAIRED RECALL@SELECTION CUTOFF: candidate minus popularity")
    print(json.dumps(report["paired_recall_vs_popularity"], indent=2))
    print(
        json.dumps(
            {
                "status": report["status"],
                "best_validation_method": report["best_validation_method"],
                "artifact_reused": report["artifact_reused"],
                "elapsed_seconds": report["elapsed_seconds"],
                "process_peak_memory_mib": report["process_peak_memory_mib"],
                "report": str(path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
