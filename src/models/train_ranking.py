"""Train grouped learning-to-rank models for observed movie reranking."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import duckdb
import joblib
import numpy as np
import sklearn
import yaml
from threadpoolctl import threadpool_limits

from src.evaluation.ranking_metrics import (
    RankingCohort,
    prepare_ranking_cohort,
    ranking_metrics,
    validate_cutoffs,
)
from src.features.resources import peak_memory_mib
from src.models.baselines import matching_audit
from src.models.boosted_regressors import estimator_library, save_native_booster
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
from src.models.ranking_baselines import RANKING_MODELS, ranking_prediction_sql
from src.models.training_data import load_matrix, matrix_size_mib
from src.utils.config import resolve_path

MODEL_NAMES = ("lightgbm_ranker", "xgboost_ranker")


def load_ranking_config(path: str | Path = "configs/ranking.yaml") -> dict[str, Any]:
    """Load the independent training and evaluation configuration."""
    with resolve_path(path).open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    if not isinstance(document, dict) or not isinstance(document.get("ranking"), dict):
        raise TypeError("Missing ranking configuration mapping.")
    config = document["ranking"]
    if config.get("version") != "1.0.0":
        raise ValueError("Unsupported ranking configuration version.")
    models = config["models"]
    if not isinstance(models, dict):
        raise TypeError("Ranking models must be a mapping.")
    if not models or not set(models) <= set(MODEL_NAMES):
        raise ValueError("Ranking configuration contains unsupported models.")
    cutoffs = validate_cutoffs(tuple(config["cutoffs"]))
    if config["selection_cutoff"] not in cutoffs:
        raise ValueError("Selection cutoff must be among the evaluation cutoffs.")
    cap = config["max_training_candidates_per_user"]
    if not isinstance(cap, int) or isinstance(cap, bool) or not 2 <= cap <= 4096:
        raise ValueError("Training query cap must be an integer from 2 to 4096.")
    budget = config["resources"]["matrix_budget_mib"]
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("Matrix budget must be positive and finite.")
    return config


def informative_query_groups(
    users: np.ndarray, movies: np.ndarray, relevance: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Find contiguous user queries with at least two distinct relevance grades."""
    users = np.asarray(users)
    movies = np.asarray(movies)
    relevance = np.asarray(relevance)
    if (
        users.ndim != 1
        or users.size == 0
        or movies.shape != users.shape
        or relevance.shape != users.shape
        or not np.issubdtype(users.dtype, np.integer)
        or not np.issubdtype(movies.dtype, np.integer)
        or not np.isin(relevance, (0, 1, 2, 3)).all()
    ):
        raise ValueError(
            "Expected aligned user/movie IDs and integer relevance grades."
        )
    if np.any(users[1:] < users[:-1]) or np.any(
        (users[1:] == users[:-1]) & (movies[1:] <= movies[:-1])
    ):
        raise ValueError("Training candidates must be unique and sorted by user/movie.")
    _, starts, sizes = np.unique(users, return_index=True, return_counts=True)
    informative = (sizes >= 2) & (
        np.minimum.reduceat(relevance, starts) < np.maximum.reduceat(relevance, starts)
    )
    if not informative.any():
        raise ValueError("No informative ranking query groups in the training sample.")
    return np.repeat(informative, sizes), sizes[informative].astype(np.int32)


def register_candidates(connection: Any, source: str, destination: str) -> None:
    """Materialize the latest observed interaction for each user/movie.

    Duplicate user/movie/timestamp keys are rejected rather than assigning
    an arbitrary latest interaction when timestamps tie.
    """
    view = quote_identifier(source)
    ties = connection.execute(f"""
        SELECT COUNT(*) FROM (
            SELECT userId, movieId, timestamp FROM {view}
            GROUP BY userId, movieId, timestamp HAVING COUNT(*) > 1
        ) AS duplicate_keys
    """).fetchone()[0]
    if ties:
        raise ValueError(
            "Duplicate candidate timestamps prevent deterministic deduplication."
        )
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE {quote_identifier(destination)} AS
        SELECT * FROM {view}
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY userId, movieId ORDER BY timestamp DESC
        ) = 1
    """)


def verify_ranking_baseline(
    report: dict[str, Any],
    metadata: dict[str, Any],
    cutoffs: tuple[int, ...],
    cohort: RankingCohort,
    computed: dict[str, Any],
) -> None:
    """Reproduce the exact held-out candidate cohort and statistical scores."""
    if (
        report.get("status") != "passed"
        or report.get("evaluation_partition") != "validation"
        or report.get("test_evaluated") is not False
        or report.get("unobserved_movies_included") is not False
        or report.get("cutoffs") != list(cutoffs)
        or report.get("duckdb_version") != duckdb.__version__
        or report.get("validation_interactions") != metadata["validation_rows"]
        or any(
            report.get(key) != metadata[key]
            for key in (
                "sample_percentage",
                "seed",
                "feature_manifest_sha256",
                "dataset_audit_sha256",
            )
        )
        or report.get("cohort") != cohort.diagnostics
        or report.get("duplicate_candidate_rows_removed")
        != metadata["validation_rows"] - cohort.input_rows
    ):
        raise ValueError("Ranking baseline differs from the audited validation cohort.")
    for name in RANKING_MODELS:
        for k in cutoffs:
            for metric in ("ndcg", "precision", "recall"):
                if not np.isclose(
                    computed[name][str(k)][metric],
                    report["models"][name][str(k)][metric],
                    rtol=1e-8,
                    atol=1e-10,
                ):
                    raise ValueError(
                        f"Ranking baseline metric differs: {name}/{k}/{metric}."
                    )


def load_ranking_samples(
    config: dict[str, Any], settings: dict[str, Any], percentage: int
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    np.ndarray,
    RankingCohort,
    dict[str, Any],
    dict[str, Any],
]:
    """Read only train and validation; split users into ordered ranking groups."""
    seed = config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    cutoffs = validate_cutoffs(tuple(settings["cutoffs"]))
    root = resolve_path(config["dataset"]["run_directory"])
    manifest = load_feature_manifest(root, config["dataset"]["expected_rows"])
    manifest_hash = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    report_root = resolve_path(config["reports"]["directory"])
    audit_path, audit = matching_audit(report_root, percentage, seed, manifest_hash)
    expected = {}
    for split in ("train", "validation"):
        item = audit["partitions"][split]
        if (
            item["sample_rows"] < 1
            or item["invalid_feature_rows"]
            or item["invalid_target_or_metadata_rows"]
        ):
            raise ValueError(f"Invalid or empty audited sample: {split}.")
        expected[split] = item["sample_rows"]
    budget = settings["resources"]["matrix_budget_mib"]
    estimate = sum(matrix_size_mib(count) for count in expected.values())
    if estimate > budget:
        raise ValueError(
            f"Matrix estimate {estimate:.1f} MiB exceeds {budget:.1f} MiB."
        )
    baseline_path = report_root / f"ranking_baselines_{percentage:03d}pct.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    metadata = {
        "sample_percentage": percentage,
        "seed": seed,
        "validation_rows": expected["validation"],
        "feature_manifest_sha256": manifest_hash,
        "dataset_audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        "ranking_baseline_sha256": hashlib.sha256(
            baseline_path.read_bytes()
        ).hexdigest(),
    }
    if (
        baseline.get("status") != "passed"
        or baseline.get("test_evaluated") is not False
        or baseline.get("cutoffs") != list(cutoffs)
        or any(
            baseline.get(key) != metadata[key]
            for key in (
                "sample_percentage",
                "seed",
                "feature_manifest_sha256",
                "dataset_audit_sha256",
            )
        )
    ):
        raise ValueError(
            "Ranking baseline is missing or does not match the audited sample."
        )

    with duckdb.connect(
        config={
            "threads": config["resources"]["threads"],
            "memory_limit": config["resources"]["memory_limit"],
        }
    ) as connection:
        register_source(connection, root, manifest, "train")
        train_view = register_sample(connection, "train", percentage, seed)
        raw_train = connection.execute(
            f"SELECT COUNT(*) FROM {quote_identifier(train_view)}"
        ).fetchone()[0]
        if raw_train != expected["train"]:
            raise ValueError("Training sample differs from audit.")
        register_candidates(connection, train_view, "rank_train_candidates")
        raw_candidate_rows = connection.execute(
            "SELECT COUNT(*) FROM rank_train_candidates"
        ).fetchone()[0]
        cap = settings["max_training_candidates_per_user"]
        connection.execute(f"""
            CREATE OR REPLACE TEMP TABLE rank_train_capped AS
            SELECT * FROM rank_train_candidates
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY userId ORDER BY timestamp DESC, movieId ASC
            ) <= {int(cap)}
        """)
        connection.execute("DROP TABLE rank_train_candidates")
        train_context = connection.execute("""
            SELECT userId, movieId, relevance FROM rank_train_capped
            ORDER BY userId, movieId, timestamp
        """).fetchnumpy()
        for vector in train_context.values():
            if np.ma.isMaskedArray(vector) and np.any(np.ma.getmaskarray(vector)):
                raise ValueError("Training candidate metadata contains missing values.")
        capped_rows = len(train_context["userId"])
        candidate_users = len(np.unique(train_context["userId"]))
        if candidate_users != audit["partitions"]["train"]["sample_users"]:
            raise ValueError("Training candidate users differ from audit.")
        keep, groups = informative_query_groups(
            train_context["userId"],
            train_context["movieId"],
            train_context["relevance"],
        )
        # SQL restricts the matrix to informative groups before converting to NumPy.
        connection.execute("""
            CREATE OR REPLACE TEMP VIEW rank_train_informative AS
            SELECT * FROM rank_train_capped
            WHERE userId IN (
                SELECT userId FROM rank_train_capped GROUP BY userId
                HAVING COUNT(*) >= 2 AND MIN(relevance) < MAX(relevance)
            )
        """)
        train_rows = int(keep.sum())
        x_train, y_train = load_matrix(
            connection, "rank_train_informative", "ranking", train_rows
        )
        if not np.array_equal(y_train, train_context["relevance"][keep]):
            raise ValueError("Training relevance labels differ from query metadata.")
        if int(groups.sum()) != train_rows:
            raise ValueError("Training query group sizes do not conserve rows.")
        connection.execute("DROP VIEW rank_train_informative")
        connection.execute("DROP TABLE rank_train_capped")

        register_source(connection, root, manifest, "validation")
        val_view = register_sample(connection, "validation", percentage, seed)
        raw_val = connection.execute(
            f"SELECT COUNT(*) FROM {quote_identifier(val_view)}"
        ).fetchone()[0]
        if raw_val != expected["validation"]:
            raise ValueError("Validation sample differs from audit.")
        register_candidates(connection, val_view, "rank_validation_candidates")
        val_rows = connection.execute(
            "SELECT COUNT(*) FROM rank_validation_candidates"
        ).fetchone()[0]
        x_val, y_val = load_matrix(
            connection, "rank_validation_candidates", "ranking", val_rows
        )
        sql = ranking_prediction_sql(
            "rank_validation_candidates", baseline["smoothing_strength"], seed
        )
        values = connection.execute(
            f"SELECT * FROM ({sql}) AS scores ORDER BY userId, movieId"
        ).fetchnumpy()

    if not np.array_equal(y_val, values["relevance"]):
        raise ValueError("Validation labels differ from baseline candidate order.")
    cohort = prepare_ranking_cohort(
        values["userId"],
        values["movieId"],
        values["relevance"],
        values["liked"],
        cutoffs,
    )
    if (
        cohort.diagnostics["candidate_users"]
        != audit["partitions"]["validation"]["sample_users"]
    ):
        raise ValueError("Validation candidate users differ from audit.")
    baselines = {name: ranking_metrics(cohort, values[name]) for name in RANKING_MODELS}
    verify_ranking_baseline(baseline, metadata, cutoffs, cohort, baselines)
    metadata.update(
        {
            "training_sample_rows": raw_train,
            "training_unique_candidates": raw_candidate_rows,
            "training_duplicate_candidates_removed": raw_train - raw_candidate_rows,
            "training_candidate_users": candidate_users,
            "training_rows": train_rows,
            "training_groups": len(groups),
            "max_training_candidates_per_user": cap,
            "training_candidates_removed_by_cap": raw_candidate_rows - capped_rows,
            "training_noninformative_groups_removed": candidate_users - len(groups),
            "training_noninformative_rows_removed": capped_rows - train_rows,
            "validation_candidates": val_rows,
            "matrix_size_mib": round(matrix_size_mib(train_rows + val_rows), 4),
            "matrix_dtype": "float32",
            "baseline_smoothing": baseline["smoothing_strength"],
        }
    )
    return (
        (x_train, y_train.astype(np.int32), groups),
        x_val,
        cohort,
        baselines,
        metadata,
    )


def make_ranker(name: str, params: dict[str, Any], seed: int, threads: int) -> Any:
    """Build CPU rankers with graded relevance and no validation fitting."""
    if threads < 1:
        raise ValueError("Thread count must be positive.")
    if name == "lightgbm_ranker":
        from lightgbm import LGBMRanker

        return LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            label_gain=[0, 1, 3, 7],
            lambdarank_truncation_level=params["truncation_level"],
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"],
            min_child_samples=params["min_child_samples"],
            reg_lambda=params["reg_lambda"],
            colsample_bytree=params["colsample_bytree"],
            max_bin=params["max_bin"],
            device_type="cpu",
            deterministic=True,
            force_col_wise=True,
            random_state=seed,
            n_jobs=threads,
            verbosity=-1,
        )
    if name == "xgboost_ranker":
        from xgboost import XGBRanker

        return XGBRanker(
            objective="rank:ndcg",
            ndcg_exp_gain=True,
            eval_metric="ndcg@10",
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            min_child_weight=params["min_child_weight"],
            reg_lambda=params["reg_lambda"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            max_bin=params["max_bin"],
            tree_method="hist",
            device="cpu",
            random_state=seed,
            n_jobs=threads,
            verbosity=0,
        )
    raise ValueError(f"Unknown ranking model: {name}")


def fit_ranker(
    estimator: Any,
    training: tuple[np.ndarray, np.ndarray, np.ndarray],
    validation: np.ndarray,
    cohort: RankingCohort,
    threads: int,
) -> dict[str, Any]:
    """Fit contiguous user groups and evaluate unchanged validation candidates."""
    x_train, y_train, groups = training
    if (
        groups.ndim != 1
        or groups.size == 0
        or not np.issubdtype(groups.dtype, np.integer)
        or np.any(groups < 2)
        or int(groups.sum()) != len(y_train)
        or len(x_train) != len(y_train)
    ):
        raise ValueError("Invalid or misaligned training query group sizes.")
    with threadpool_limits(limits=threads):
        started = perf_counter()
        estimator.fit(x_train, y_train, group=groups)
        fit_seconds = perf_counter() - started
        started = perf_counter()
        scores = np.asarray(estimator.predict(validation), dtype=np.float64)
        prediction_seconds = perf_counter() - started
    return {
        "metrics": ranking_metrics(cohort, scores),
        "fit_seconds": round(fit_seconds, 4),
        "prediction_seconds": round(prediction_seconds, 4),
    }


def train_ranking(
    config: dict[str, Any],
    settings: dict[str, Any],
    percentage: int,
    run_name: str,
    names: tuple[str, ...] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Train and publish complete validated model artifacts."""
    started = perf_counter()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_name):
        raise ValueError("Invalid ranking run name.")
    if names is None:
        names = tuple(settings["models"])
    if (
        not names
        or len(set(names)) != len(names)
        or not set(names) <= set(MODEL_NAMES)
        or not set(names) <= set(settings["models"])
    ):
        raise ValueError("Select distinct configured ranking models.")
    root = resolve_path(settings["artifacts"]["directory"])
    root.mkdir(parents=True, exist_ok=True)
    destination = root / run_name
    output = resolve_path(config["reports"]["directory"]) / f"{run_name}.json"
    if destination.exists() or output.exists():
        raise FileExistsError(f"Ranking experiment already exists: {run_name}")
    train, validation, cohort, baselines, metadata = load_ranking_samples(
        config, settings, percentage
    )
    cutoff = str(settings["selection_cutoff"])
    benchmark = max(baselines, key=lambda name: baselines[name][cutoff]["ndcg"])
    benchmark_ndcg = baselines[benchmark][cutoff]["ndcg"]
    threads = config["resources"]["threads"]
    seed = config["sampling"]["seed"]
    results = {}
    with TemporaryDirectory(prefix=".ranking_", dir=root) as staging:
        pending = Path(staging) / "output"
        pending.mkdir()
        for name in names:
            print(
                f"Training {name} on {metadata['training_rows']:,} rows "
                f"and {metadata['training_groups']:,} groups...",
                flush=True,
            )
            params = settings["models"][name]
            estimator = make_ranker(name, params, seed, threads)
            result = fit_ranker(estimator, train, validation, cohort, threads)
            library_name = name.removesuffix("_ranker")
            library = estimator_library(library_name)
            artifact = pending / f"{name}.joblib"
            joblib.dump(
                {
                    "task": "ranking",
                    "target": "relevance",
                    "model_name": name,
                    "estimator": estimator,
                    "feature_columns": FEATURE_COLUMNS,
                    "matrix_dtype": "float32",
                    "score_semantics": "ordinal ranking score, not calibrated probability",
                    "estimator_library": library,
                    "scikit_learn_version": sklearn.__version__,
                },
                artifact,
                compress=3,
            )
            native = save_native_booster(library_name, estimator, pending)
            results[name] = {
                **result,
                "parameters": params,
                "estimator_library": library,
                "artifact": artifact.name,
                "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                "native_artifact": {
                    "filename": native.name,
                    "sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
                }
                if native is not None
                else None,
                "ndcg_delta_vs_best_baseline": result["metrics"][cutoff]["ndcg"]
                - benchmark_ndcg,
            }
            del estimator
        best = max(results, key=lambda name: results[name]["metrics"][cutoff]["ndcg"])
        report = {
            "status": "passed",
            "task": "ranking",
            "run_name": run_name,
            "evaluation_partition": "validation",
            "test_evaluated": False,
            "evaluation_scope": "observed held-out movie reranking, not full-catalog retrieval",
            "training_scope": (
                "observed training interactions grouped by user across the training period; "
                "very long training queries capped to the most recent unique candidates"
            ),
            "unobserved_movies_included": False,
            "candidate_selection": "latest observed interaction per user/movie within each split",
            "metric_averaging": "macro average over fixed eligible validation user cohort",
            "graded_gain": "2^relevance - 1",
            "feature_columns": list(FEATURE_COLUMNS),
            "predictor_count": len(FEATURE_COLUMNS),
            "cutoffs": list(cohort.cutoffs),
            "selection_metric": f"ndcg@{cutoff}",
            "cohort": cohort.diagnostics,
            "baselines": baselines,
            "best_baseline": benchmark,
            "models": results,
            "best_trainable_model": best,
            **metadata,
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "threads": threads,
            "elapsed_seconds": round(perf_counter() - started, 4),
            "process_peak_memory_mib": round(peak_memory_mib(), 4),
        }
        write_report(report, pending / "manifest.json")
        if destination.exists() or output.exists():
            raise FileExistsError(f"Ranking experiment already exists: {run_name}")
        pending.rename(destination)
    return report, destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--ranking-config", default="configs/ranking.yaml")
    parser.add_argument("--sample-percentage", type=int, default=10)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES)
    parser.add_argument("--run-name")
    args = parser.parse_args()
    config = load_model_config(args.config)
    settings = load_ranking_config(args.ranking_config)
    run_name = args.run_name or f"ranking_{args.sample_percentage:03d}pct"
    report, directory = train_ranking(
        config,
        settings,
        args.sample_percentage,
        run_name,
        tuple(args.models) if args.models else None,
    )
    output = resolve_path(config["reports"]["directory"]) / f"{run_name}.json"
    write_report(report, output)
    print(f"\nTraining candidates: {report['training_rows']:,}")
    print(f"Training groups: {report['training_groups']:,}")
    print(
        f"Candidates removed by training query cap: {report['training_candidates_removed_by_cap']:,}"
    )
    print(
        f"Noninformative groups removed: {report['training_noninformative_groups_removed']:,}"
    )
    print(f"Validation candidates: {report['validation_candidates']:,}")
    print(f"Eligible validation users: {report['cohort']['eligible_users']:,}")
    for k in report["cutoffs"]:
        print(f"\nOBSERVED VALIDATION RERANKING @ {k}")
        print(f"{'Model':28s} {'NDCG':>10s} {'Precision':>10s} {'Recall':>10s}")
        combined = {
            **report["baselines"],
            **{name: item["metrics"] for name, item in report["models"].items()},
        }
        for name, metrics in combined.items():
            values = metrics[str(k)]
            print(
                f"{name:28s} {values['ndcg']:10.5f} "
                f"{values['precision']:10.5f} {values['recall']:10.5f}"
            )
    print(
        json.dumps(
            {
                "status": report["status"],
                "best_baseline": report["best_baseline"],
                "best_trainable_model": report["best_trainable_model"],
                "elapsed_seconds": report["elapsed_seconds"],
                "process_peak_memory_mib": report["process_peak_memory_mib"],
                "report": str(output),
                "artifact_directory": str(directory),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
