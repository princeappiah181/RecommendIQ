"""Compare fixed-budget hybrid candidate policies on the matching validation cohort."""

import argparse
import json
import math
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
from src.models.collaborative_retrieval import (
    CollaborativeGenerator,
    digest,
    fit_or_load,
    load_collaborative_config,
    paired_recall,
    verify_baseline,
)
from src.models.dataset import (
    load_feature_manifest,
    load_model_config,
    register_sample,
    register_source,
    validate_sampling,
)
from src.models.prepare import write_report
from src.models.retrieval import (
    CandidateGenerator,
    grouped_history,
    load_catalog,
    load_retrieval_config,
)
from src.utils.config import resolve_path

BASE_METHODS = ("popularity", "svd_dot", "svd_cosine", "genre_quality_hybrid")


def load_hybrid_config(path: str | Path) -> dict[str, Any]:
    with resolve_path(path).open(encoding="utf-8") as file:
        settings = yaml.safe_load(file)["hybrid_retrieval"]
    validate_hybrid_config(settings)
    return settings


def validate_hybrid_config(settings: dict[str, Any]) -> None:
    if settings.get("version") != "1.0.0":
        raise ValueError("Unsupported hybrid retrieval configuration version.")
    for name, minimum, maximum in (
        ("source_depth", 1, 10000),
        ("rrf_constant", 1, 10000),
        ("bootstrap_repetitions", 100, 10000),
    ):
        if type(settings[name]) is not int or not minimum <= settings[name] <= maximum:
            raise ValueError(f"Invalid hybrid retrieval setting: {name}")
    if not settings["policies"]:
        raise ValueError("At least one hybrid retrieval policy is required.")
    for name, policy in settings["policies"].items():
        if name in BASE_METHODS or not name.isidentifier():
            raise ValueError("Invalid hybrid policy name.")
        if policy["method"] == "rrf":
            weights = policy["weights"]
            if (
                len(weights) < 2
                or not set(weights) <= set(BASE_METHODS)
                or "svd_dot" not in weights
                or any(not math.isfinite(w) or w <= 0 for w in weights.values())
                or not math.isclose(sum(weights.values()), 1.0)
            ):
                raise ValueError(
                    "RRF weights must be positive, sum to one and include SVD dot."
                )
        elif policy["method"] == "interleave":
            schedule = policy["schedule"]
            if (
                len(set(schedule)) < 2
                or not set(schedule) <= set(BASE_METHODS)
                or "svd_dot" not in schedule
            ):
                raise ValueError(
                    "Interleaving must include SVD dot and a complementary source."
                )
        else:
            raise ValueError("Unsupported hybrid policy method.")


def checked_sources(sources: dict[str, np.ndarray]) -> None:
    if not sources:
        raise ValueError("At least one retrieval source is required.")
    for name, values in sources.items():
        if (
            values.ndim != 1
            or not np.issubdtype(values.dtype, np.integer)
            or len(np.unique(values)) != len(values)
        ):
            raise ValueError(f"Source {name} must provide unique integer movie IDs.")


def reciprocal_rank_fusion(
    sources: dict[str, np.ndarray],
    weights: dict[str, float],
    k: int,
    constant: int,
) -> np.ndarray:
    """Combine independent ranks using weighted reciprocal ranks; movie ID breaks ties."""
    checked_sources(sources)
    if k < 1 or constant < 1 or not weights or not set(weights) <= set(sources):
        raise ValueError("Invalid reciprocal rank fusion inputs.")
    if any(
        not math.isfinite(weight) or weight <= 0 for weight in weights.values()
    ) or not math.isclose(sum(weights.values()), 1.0):
        raise ValueError("RRF weights must be positive and sum to one.")
    scores: dict[int, float] = {}
    for name, weight in weights.items():
        for rank, movie in enumerate(sources[name], 1):
            key = int(movie)
            scores[key] = scores.get(key, 0.0) + weight / (constant + rank)
    order = sorted(scores, key=lambda movie: (-scores[movie], movie))
    return np.asarray(order[:k], dtype=np.int64)


def interleave_unique(
    sources: dict[str, np.ndarray],
    schedule: list[str],
    k: int,
) -> np.ndarray:
    """Take one unseen movie per scheduled source, skipping duplicate and exhausted lists."""
    checked_sources(sources)
    if k < 1 or not schedule or not set(schedule) <= set(sources):
        raise ValueError("Invalid interleaving schedule or budget.")
    pointers = dict.fromkeys(schedule, 0)
    seen: set[int] = set()
    output = []
    while len(output) < k:
        previous = len(output)
        for name in schedule:
            values = sources[name]
            index = pointers[name]
            while index < len(values) and int(values[index]) in seen:
                index += 1
            if index < len(values):
                movie = int(values[index])
                output.append(movie)
                seen.add(movie)
                index += 1
            pointers[name] = index
            if len(output) == k:
                break
        if len(output) == previous:
            break
    return np.asarray(output, dtype=np.int64)


class HybridGenerator:
    """Frozen source depth and policies; no held-out labels enter candidate scoring."""

    def __init__(
        self,
        collaborative: CollaborativeGenerator,
        content: CandidateGenerator,
        settings: dict[str, Any],
    ) -> None:
        validate_hybrid_config(settings)
        if not np.array_equal(
            collaborative.catalog.movie_ids, content.catalog.movie_ids
        ):
            raise ValueError("Hybrid sources must share the same training catalog.")
        self.collaborative = collaborative
        self.content = content
        self.settings = settings
        self.catalog = collaborative.catalog

    def recommend(
        self, user: int, seen: np.ndarray, liked: np.ndarray, k: int
    ) -> tuple[dict[str, np.ndarray], bool]:
        depth = self.settings["source_depth"]
        if not 1 <= k <= depth:
            raise ValueError("Candidate budget must not exceed fixed source depth.")
        collaborative, personalized = self.collaborative.recommend(user, seen, depth)
        content, _ = self.content.recommend(seen, liked, depth)
        sources = {
            **collaborative,
            "genre_quality_hybrid": content["genre_quality_hybrid"],
        }
        result = {name: sources[name][:k] for name in BASE_METHODS}
        for name, policy in self.settings["policies"].items():
            if not personalized:
                result[name] = result["popularity"].copy()
            elif policy["method"] == "rrf":
                result[name] = reciprocal_rank_fusion(
                    sources, policy["weights"], k, self.settings["rrf_constant"]
                )
            else:
                result[name] = interleave_unique(sources, policy["schedule"], k)
        expected = min(k, len(self.catalog.movie_ids) - len(np.unique(seen)))
        if any(len(values) != expected for values in result.values()):
            raise ValueError(
                "Hybrid policy failed to conserve the fixed candidate budget."
            )
        return result, personalized


def compare_vectors(
    reference: list[float], candidate: list[float], repetitions: int, seed: int
) -> dict[str, Any]:
    result = paired_recall(reference, candidate, repetitions, seed)
    result["direction"] = "candidate_minus_svd_dot"
    return result


def run(
    config: dict[str, Any],
    retrieval: dict[str, Any],
    collaborative: dict[str, Any],
    settings: dict[str, Any],
    percentage: int,
) -> dict[str, Any]:
    started = perf_counter()
    validate_hybrid_config(settings)
    seed = config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    cutoffs = validate_cutoffs(tuple(retrieval["cutoffs"]))
    cutoff = retrieval["selection_cutoff"]
    if max(cutoffs) > settings["source_depth"]:
        raise ValueError("Source depth must cover all benchmark candidate budgets.")
    root = resolve_path(config["dataset"]["run_directory"])
    manifest = load_feature_manifest(root, config["dataset"]["expected_rows"])
    feature_hash = digest(root / "manifest.json")
    reports = resolve_path(config["reports"]["directory"])
    audit_path, audit = matching_audit(reports, percentage, seed, feature_hash)
    baseline_path = reports / f"retrieval_baselines_{percentage:03d}pct.json"
    collaborative_path = reports / f"collaborative_retrieval_{percentage:03d}pct.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    source = json.loads(collaborative_path.read_text(encoding="utf-8"))
    contract = {
        "sample_percentage": percentage,
        "seed": seed,
        "feature_manifest_sha256": feature_hash,
        "dataset_audit_sha256": digest(audit_path),
        "duckdb_version": duckdb.__version__,
        "cutoffs": list(cutoffs),
        "selection_metric": f"recall_known_macro@{cutoff}",
    }
    verify_baseline(baseline, contract)
    verify_baseline(
        source, {**contract, "baseline_report_sha256": digest(baseline_path)}
    )
    if (
        baseline.get("smoothing") != retrieval["smoothing"]
        or baseline.get("content_weight") != retrieval["content_weight"]
    ):
        raise ValueError("Content source settings differ from the retrieval baseline.")
    threads = config["resources"]["threads"]
    with duckdb.connect(
        config={"threads": threads, "memory_limit": config["resources"]["memory_limit"]}
    ) as connection:
        train = register_source(connection, root, manifest, "train")
        catalog = load_catalog(connection, train)
        train_rows = int(catalog.counts.sum())
        train_max = connection.execute(
            f"SELECT MAX(timestamp) FROM {train}"
        ).fetchone()[0]
        if train_rows != config["dataset"]["expected_rows"]["train"]:
            raise ValueError("Training catalog count differs from the manifest.")
        artifact_dir = (
            resolve_path(collaborative["artifacts"]["directory"])
            / collaborative["artifacts"]["run_name"]
        )
        if not artifact_dir.is_dir():
            raise FileNotFoundError(
                "Train collaborative factors before hybrid retrieval."
            )
        factors, fit_report, artifact_dir, reused = fit_or_load(
            connection,
            train,
            catalog,
            collaborative,
            {
                "feature_manifest_sha256": feature_hash,
                "seed": seed,
                "training_rows": train_rows,
                "train_max_timestamp": int(train_max),
                "training_catalog_movies": len(catalog.movie_ids),
            },
            threads,
        )
        if (
            not reused
            or source["factor_artifact_sha256"] != fit_report["artifact_sha256"]
            or source["artifact_manifest_sha256"]
            != digest(artifact_dir / "manifest.json")
        ):
            raise ValueError(
                "Hybrid retrieval must reuse the exact benchmarked collaborative factors."
            )
        register_source(connection, root, manifest, "validation")
        validation = register_sample(connection, "validation", percentage, seed)
        validation_min = connection.execute(
            f"SELECT MIN(timestamp) FROM {validation}"
        ).fetchone()[0]
        if validation_min is None or train_max >= validation_min:
            raise ValueError("Training must precede validation.")
        connection.execute(
            f"CREATE TEMP TABLE hybrid_users AS SELECT DISTINCT userId FROM {validation}"
        )
        rows = connection.execute(f"""
            SELECT t.userId, t.movieId, ARG_MAX(t.liked, t.timestamp) AS liked
            FROM {train} t JOIN hybrid_users q ON t.userId = q.userId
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
        raise ValueError("Hybrid validation cohort differs from audit.")
    common = {
        "validation_rows": validation_rows,
        "query_users": len(truth),
        "train_max_timestamp": int(train_max),
        "sample_validation_min_timestamp": int(validation_min),
        "training_interactions": train_rows,
        "training_catalog_movies": len(catalog.movie_ids),
    }
    verify_baseline(source, common)
    verify_baseline(baseline, {**common, "validation_unique_pairs": len(val["liked"])})
    generator = HybridGenerator(
        CollaborativeGenerator(catalog, factors),
        CandidateGenerator(
            catalog, retrieval["smoothing"], retrieval["content_weight"]
        ),
        settings,
    )
    names = (*BASE_METHODS, *settings["policies"])
    accumulators = {
        name: RetrievalAccumulator(cutoffs, catalog.movie_ids) for name in names
    }
    vectors = {name: [] for name in names}
    warm_flags = []
    known_catalog = set(map(int, catalog.movie_ids))
    empty = np.array([], dtype=catalog.movie_ids.dtype)
    personalized_users = 0
    print(
        f"Comparing fixed-budget retrieval policies for {len(truth):,} users...",
        flush=True,
    )
    retrieval_started = perf_counter()
    with threadpool_limits(limits=threads):
        for user, (movies, labels) in truth.items():
            seen, liked = history.get(user, (empty, empty))
            predictions, personalized = generator.recommend(
                user, seen, seen[liked == 1], max(cutoffs)
            )
            personalized_users += int(personalized)
            seen_set = set(map(int, seen))
            novel = set(map(int, movies[labels == 1])) - seen_set
            known = novel & known_catalog
            if known:
                warm_flags.append(bool(len(seen)))
            for name, candidates in predictions.items():
                accumulators[name].update(
                    candidates, known, novel, seen=seen_set, cold=not len(seen)
                )
                if known:
                    vectors[name].append(
                        len(known.intersection(candidates[:cutoff])) / len(known)
                    )
    results = {name: value.report() for name, value in accumulators.items()}
    for name in BASE_METHODS:
        reference = baseline if name == "genre_quality_hybrid" else source
        if results[name] != reference["methods"][name]:
            raise ValueError(
                f"Source retrieval results could not be reproduced: {name}"
            )
    if personalized_users != source["personalized_query_users"]:
        raise ValueError(
            "Hybrid personalized cohort differs from collaborative benchmark."
        )
    mask = np.array(warm_flags, dtype=bool)
    repetitions = settings["bootstrap_repetitions"]
    comparisons = {
        name: {
            "all_users": compare_vectors(
                vectors["svd_dot"], vectors[name], repetitions, seed
            ),
            "warm_users": compare_vectors(
                np.asarray(vectors["svd_dot"])[mask].tolist(),
                np.asarray(vectors[name])[mask].tolist(),
                repetitions,
                seed,
            ),
        }
        for name in names
        if name != "svd_dot"
    }
    selected = max(
        names,
        key=lambda name: results[name]["metrics"][str(cutoff)]["recall_known_macro"],
    )
    return {
        **contract,
        **common,
        "status": "passed",
        "task": "hybrid_retrieval",
        "evaluation_partition": "validation",
        "test_evaluated": False,
        "evaluation_scope": baseline["evaluation_scope"],
        "selection_scope": "exploratory fixed-weight validation comparison",
        "personalized_query_users": personalized_users,
        "popularity_fallback_users": len(truth) - personalized_users,
        "baseline_report_sha256": digest(baseline_path),
        "collaborative_report_sha256": digest(collaborative_path),
        "artifact_manifest_sha256": digest(artifact_dir / "manifest.json"),
        "factor_artifact_sha256": fit_report["artifact_sha256"],
        "artifact_directory": str(artifact_dir),
        "hybrid_settings": settings,
        "retrieval_settings": retrieval,
        "methods": results,
        "paired_recall_vs_svd_dot": comparisons,
        "best_validation_method": selected,
        "retrieval_seconds": round(perf_counter() - retrieval_started, 4),
        "elapsed_seconds": round(perf_counter() - started, 4),
        "process_peak_memory_mib": round(peak_memory_mib(), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--retrieval-config", default="configs/retrieval.yaml")
    parser.add_argument("--collaborative-config", default="configs/collaborative.yaml")
    parser.add_argument("--hybrid-config", default="configs/hybrid_retrieval.yaml")
    parser.add_argument("--sample-percentage", type=int, default=10)
    args = parser.parse_args()
    config = load_model_config(args.config)
    retrieval = load_retrieval_config(args.retrieval_config)
    collaborative = load_collaborative_config(args.collaborative_config)
    settings = load_hybrid_config(args.hybrid_config)
    validate_sampling(args.sample_percentage, config["sampling"]["seed"])
    path = (
        resolve_path(config["reports"]["directory"])
        / f"hybrid_retrieval_{args.sample_percentage:03d}pct.json"
    )
    if path.exists():
        raise FileExistsError(f"Report already exists: {path}")
    report = run(config, retrieval, collaborative, settings, args.sample_percentage)
    write_report(report, path)

    def fmt(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.5f}"

    print(
        f"Personalized queries: {report['personalized_query_users']:,}; popularity fallback: {report['popularity_fallback_users']:,}"
    )
    for k in report["cutoffs"]:
        print(f"\nHYBRID RETRIEVAL @ {k}")
        print(
            f"{'Method':34s} {'Recall known':>12s} {'Recall all':>12s} {'Warm':>10s} {'Cold':>10s} {'Coverage':>10s}"
        )
        for name, values in report["methods"].items():
            metrics = values["metrics"][str(k)]
            columns = (
                "recall_known_macro",
                "recall_all_novel_macro",
                "warm_recall_known",
                "cold_recall_known",
                "catalog_coverage",
            )
            print(
                f"{name:34s} "
                + " ".join(
                    fmt(metrics[key]).rjust(12 if i < 2 else 10)
                    for i, key in enumerate(columns)
                )
            )
    print("\nPAIRED RECALL@SELECTION CUTOFF: candidate minus SVD dot")
    for name, results in report["paired_recall_vs_svd_dot"].items():
        print(name)
        for cohort, result in results.items():
            print(
                f"  {cohort}: delta={fmt(result['delta'])}, CI=[{fmt(result['ci95_lower'])}, {fmt(result['ci95_upper'])}]"
            )
    print(
        json.dumps(
            {
                "status": report["status"],
                "best_validation_method": report["best_validation_method"],
                "elapsed_seconds": report["elapsed_seconds"],
                "process_peak_memory_mib": report["process_peak_memory_mib"],
                "report": str(path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
