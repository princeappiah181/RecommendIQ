"""Compare saved regression, preference and ranker scores on fixed validation lists."""

import argparse
import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import duckdb
import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from src.evaluation.baseline_metrics import classification_metrics, regression_metrics
from src.evaluation.ranking_diagnostics import (
    cold_user_ndcg,
    paired_ndcg_bootstrap,
    per_user_percentile,
    user_ndcg,
)
from src.evaluation.ranking_metrics import (
    prepare_ranking_cohort,
    ranking_metrics,
    validate_cutoffs,
)
from src.features.resources import peak_memory_mib
from src.models.baselines import matching_audit
from src.models.classification_policies import (
    load_xgboost,
    policy_predictions,
    verify_source,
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
from src.models.diagnose_regression import baseline_context_sql
from src.models.prepare import write_report
from src.models.ranking_baselines import RANKING_MODELS, ranking_prediction_sql
from src.models.residual_regression import feature_subset, gated_predictions
from src.models.train_classification import (
    classification_context_sql,
    load_classification_config,
    positive_probabilities,
    verify_context,
)
from src.models.train_ranking import (
    MODEL_NAMES,
    load_ranking_config,
    register_candidates,
    verify_ranking_baseline,
)
from src.models.training_data import load_matrix, verify_baseline_report
from src.utils.config import resolve_path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("Unsafe experiment or model name.")
    return name


def verify_validation_source(report: dict[str, Any], metadata: dict[str, Any]) -> None:
    """Require the same validation population and prohibit test-derived inputs."""
    keys = (
        "sample_percentage",
        "seed",
        "validation_rows",
        "feature_manifest_sha256",
        "dataset_audit_sha256",
    )
    if (
        report.get("status") != "passed"
        or report.get("evaluation_partition") != "validation"
        or report.get("test_evaluated") is not False
        or any(report.get(key) != metadata[key] for key in keys)
    ):
        raise ValueError("Saved source does not match the audited validation sample.")


def validate_selection(
    selection: dict[str, Any], metadata: dict[str, Any], task: str
) -> None:
    if (
        selection.get("status") != "selected_on_validation"
        or selection.get("task") != task
        or selection.get("test_evaluated") is not False
        or any(
            selection.get(key) != metadata[key]
            for key in (
                "sample_percentage",
                "feature_manifest_sha256",
                "dataset_audit_sha256",
            )
        )
    ):
        raise ValueError(f"Selected {task} model does not match validation data.")


def trusted_bundle(
    directory: Path,
    name: str,
    info: dict[str, Any],
    task: str,
    columns: tuple[str, ...],
) -> dict[str, Any]:
    """Load only own local experiment artifacts with matching digests and versions."""
    filename = f"{safe_name(name)}.joblib"
    if info.get("artifact") != filename:
        raise ValueError("Unexpected experiment artifact filename.")
    path = directory / filename
    if digest(path) != info["artifact_sha256"]:
        raise ValueError("Experiment artifact checksum differs.")
    # Joblib can execute serialized code. Only load your own trusted local artifacts.
    bundle = joblib.load(path)
    library = bundle["estimator_library"]
    if (
        bundle.get("model_name") != name
        or bundle.get("task") != task
        or tuple(bundle.get("feature_columns", ())) != columns
        or bundle.get("scikit_learn_version") != sklearn.__version__
        or library.get("package") not in ("lightgbm", "xgboost")
        or version(library["package"]) != library.get("version")
        or (
            info.get("estimator_library") is not None
            and info["estimator_library"] != library
        )
    ):
        raise ValueError("Experiment artifact metadata or package version differs.")
    return bundle


def regression_scores(
    matrix: np.ndarray,
    base: np.ndarray,
    cold: np.ndarray,
    bundle: dict[str, Any],
) -> np.ndarray:
    """Apply the selected warm-user residual correction and cold-user baseline."""
    columns, indices = feature_subset("history_affinity")
    if tuple(bundle["feature_columns"]) != columns:
        raise ValueError("Residual feature subset differs from the selected model.")
    candidate = np.asarray(base, dtype=np.float64).copy()
    warm = np.flatnonzero(np.asarray(cold) == 0)
    if warm.size:
        residual = np.asarray(
            bundle["estimator"].predict(matrix[np.ix_(warm, indices)]), dtype=np.float64
        )
        if residual.shape != warm.shape or not np.isfinite(residual).all():
            raise ValueError("Invalid residual predictions.")
        candidate[warm] += residual
    return gated_predictions(base, candidate, cold)


def derived_scores(
    users: np.ndarray,
    cold: np.ndarray,
    movie_rate: np.ndarray,
    residual: np.ndarray,
    preference: np.ndarray,
    lightgbm: np.ndarray,
    xgboost: np.ndarray,
) -> dict[str, np.ndarray]:
    """Construct fixed cold-start gates and equal-weight query percentile fusions."""
    users = np.asarray(users)
    cold = np.asarray(cold)
    arrays = [
        np.asarray(s, dtype=np.float64)
        for s in (movie_rate, residual, preference, lightgbm, xgboost)
    ]
    if (
        users.ndim != 1
        or cold.shape != users.shape
        or not np.isin(cold, (0, 1)).all()
        or any(a.shape != users.shape or not np.isfinite(a).all() for a in arrays)
    ):
        raise ValueError("Invalid score or cohort alignment.")
    movie_rate, residual, preference, lightgbm, xgboost = arrays
    cold_lgbm = np.where(cold == 1, movie_rate, lightgbm)
    cold_xgb = np.where(cold == 1, movie_rate, xgboost)
    r = per_user_percentile(users, residual)
    p = per_user_percentile(users, preference)
    x = per_user_percentile(users, xgboost)
    return {
        "selected_residual_regression": residual,
        "selected_preference_classifier": preference,
        "lightgbm_ranker": lightgbm,
        "xgboost_ranker": xgboost,
        "gated_lightgbm_ranker": cold_lgbm,
        "gated_xgboost_ranker": cold_xgb,
        "fusion_rating_preference": (r + p) / 2.0,
        "fusion_rating_preference_ranker": (r + p + x) / 3.0,
    }


def verify_metric_values(
    actual: dict[str, Any], recorded: dict[str, Any], keys: tuple[str, ...]
) -> None:
    for key in keys:
        if not np.isclose(actual[key], recorded[key], rtol=1e-6, atol=1e-9):
            raise ValueError(f"Saved model metric could not be reproduced: {key}.")


def compare(
    config: dict[str, Any],
    ranking: dict[str, Any],
    classification: dict[str, Any],
    percentage: int,
    ranking_run: str,
    repetitions: int,
) -> dict[str, Any]:
    started = perf_counter()
    seed = config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    cutoffs = validate_cutoffs(tuple(ranking["cutoffs"]))
    cutoff = ranking["selection_cutoff"]
    root = resolve_path(config["dataset"]["run_directory"])
    report_root = resolve_path(config["reports"]["directory"])
    artifact_root = resolve_path(ranking["artifacts"]["directory"])
    manifest = load_feature_manifest(root, config["dataset"]["expected_rows"])
    manifest_hash = digest(root / "manifest.json")
    audit_path, audit = matching_audit(report_root, percentage, seed, manifest_hash)
    rows = audit["partitions"]["validation"]["sample_rows"]
    metadata = {
        "sample_percentage": percentage,
        "seed": seed,
        "validation_rows": rows,
        "feature_manifest_sha256": manifest_hash,
        "dataset_audit_sha256": digest(audit_path),
    }
    baseline_path = report_root / f"baselines_{percentage:03d}pct.json"
    baseline = verify_baseline_report(baseline_path, metadata)
    smoothing = baseline["smoothing_strength"]
    baseline_hash = digest(baseline_path)
    rank_baseline_path = report_root / f"ranking_baselines_{percentage:03d}pct.json"
    rank_baseline = read_json(rank_baseline_path)
    rank_hash = digest(rank_baseline_path)

    reg_selection_path = report_root / "regression_selection.json"
    cls_selection_path = report_root / "classification_selection.json"
    reg_selection = read_json(reg_selection_path)
    cls_selection = read_json(cls_selection_path)
    validate_selection(reg_selection, metadata, "rating_regression")
    validate_selection(cls_selection, metadata, "preference_classification")
    if (
        reg_selection.get("model_name") != "residual_history_affinity"
        or reg_selection.get("user_cold_policy") != "use_baseline"
        or cls_selection.get("selected_policy") != "cold_user_movie_rate"
        or cls_selection.get("cold_user_policy") != "movie_rate_shrunk"
        or cls_selection.get("classification_threshold") != classification["threshold"]
        or reg_selection.get(
            "baseline_smoothing", reg_selection.get("smoothing_strength")
        )
        != smoothing
        or cls_selection.get("baseline_smoothing") != smoothing
        or rank_baseline.get("smoothing_strength") != smoothing
    ):
        raise ValueError(
            "Selected models or ranking baseline use different routing or smoothing."
        )

    reg_dir = artifact_root / safe_name(reg_selection["run_name"])
    reg_path = reg_dir / "manifest.json"
    reg_manifest = read_json(reg_path)
    verify_validation_source(reg_manifest, metadata)
    reg_info = reg_manifest["models"]["residual_history_affinity"]
    columns, _ = feature_subset("history_affinity")
    if (
        reg_manifest.get("baseline_report_sha256") != baseline_hash
        or reg_manifest.get("baseline_smoothing") != smoothing
        or reg_info.get("artifact_sha256") != reg_selection["artifact_sha256"]
        or tuple(reg_selection["feature_columns"]) != columns
        or reg_info["metrics"] != reg_selection["validation_metrics"]
    ):
        raise ValueError("Regression selection does not match its source experiment.")
    reg_bundle = trusted_bundle(
        reg_dir, "residual_history_affinity", reg_info, "residual_regression", columns
    )
    if (
        tuple(reg_bundle.get("full_feature_columns", ())) != FEATURE_COLUMNS
        or reg_bundle.get("statistical_baseline") != "user_movie_bias"
        or reg_bundle.get("baseline_smoothing") != smoothing
        or reg_bundle.get("user_cold_policy") != "use_baseline"
        or tuple(reg_bundle.get("prediction_bounds", ())) != (0.5, 5.0)
    ):
        raise ValueError("Residual routing metadata differs from selection.")

    cls_dir = artifact_root / safe_name(cls_selection["source_run"])
    cls_path = cls_dir / "manifest.json"
    cls_source = read_json(cls_path)
    verify_source(cls_source, metadata, classification, baseline_hash)
    cls_info = cls_source["models"]["xgboost"]
    cls_policy_path = report_root / f"classification_policies_{percentage:03d}pct.json"
    policy_report = read_json(cls_policy_path)
    verify_validation_source(policy_report, metadata)
    if (
        digest(cls_policy_path) != cls_selection["policy_report_sha256"]
        or policy_report["source_manifest_sha256"] != digest(cls_path)
        or cls_info["artifact_sha256"] != cls_selection["source_artifact_sha256"]
        or policy_report["source_artifact_sha256"] != cls_info["artifact_sha256"]
        or policy_report["policies"]["cold_user_movie_rate"]
        != cls_selection["validation_metrics"]
    ):
        raise ValueError(
            "Classification selection does not match its policy comparison."
        )
    classifier = load_xgboost(cls_dir, cls_info, classification["threshold"])

    rank_dir = artifact_root / safe_name(ranking_run)
    rank_path = rank_dir / "manifest.json"
    rank_source = read_json(rank_path)
    verify_validation_source(rank_source, metadata)
    if (
        rank_source.get("task") != "ranking"
        or rank_source.get("cutoffs") != list(cutoffs)
        or rank_source.get("ranking_baseline_sha256") != rank_hash
        or tuple(rank_source.get("feature_columns", ())) != FEATURE_COLUMNS
        or rank_source.get("cohort") != rank_baseline["cohort"]
    ):
        raise ValueError("Ranking experiment differs from the baseline contract.")

    with duckdb.connect(
        config={
            "threads": config["resources"]["threads"],
            "memory_limit": config["resources"]["memory_limit"],
        }
    ) as connection:
        register_source(connection, root, manifest, "validation")
        view = register_sample(connection, "validation", percentage, seed)
        if (
            connection.execute(
                f"SELECT COUNT(*) FROM {quote_identifier(view)}"
            ).fetchone()[0]
            != rows
        ):
            raise ValueError("Validation sample differs from audit.")
        register_candidates(connection, view, "compare_candidates")
        candidates = connection.execute(
            "SELECT COUNT(*) FROM compare_candidates"
        ).fetchone()[0]
        matrix, labels = load_matrix(
            connection, "compare_candidates", "ranking", candidates
        )
        sql = ranking_prediction_sql("compare_candidates", smoothing, seed)
        values = connection.execute(
            f"SELECT * FROM ({sql}) AS scores ORDER BY userId, movieId"
        ).fetchnumpy()
        reg_context = connection.execute(
            baseline_context_sql("compare_candidates", smoothing)
        ).fetchnumpy()
        cls_context = connection.execute(
            classification_context_sql("compare_candidates", smoothing)
        ).fetchnumpy()

    for vector in (*reg_context.values(), *cls_context.values(), *values.values()):
        if np.ma.isMaskedArray(vector) and np.any(np.ma.getmaskarray(vector)):
            raise ValueError("Missing validation values.")
        if np.asarray(vector).shape != (candidates,):
            raise ValueError("Invalid validation candidate vector shape.")
    if (
        not np.array_equal(labels, values["relevance"])
        or not np.array_equal(reg_context["userId"], values["userId"])
        or any(
            not np.array_equal(reg_context[k], cls_context[k])
            for k in ("user_is_cold", "movie_is_cold")
        )
    ):
        raise ValueError(
            "Prediction context alignment differs from ranking candidates."
        )
    verify_context(cls_context, matrix, values["liked"])
    cohort = prepare_ranking_cohort(
        values["userId"], values["movieId"], labels, values["liked"], cutoffs
    )
    baselines = {name: ranking_metrics(cohort, values[name]) for name in RANKING_MODELS}
    verify_ranking_baseline(rank_baseline, metadata, cutoffs, cohort, baselines)
    if cohort.diagnostics != rank_source["cohort"]:
        raise ValueError("Saved ranker candidate cohort differs.")
    cold = cls_context["user_is_cold"]
    with threadpool_limits(limits=config["resources"]["threads"]):
        residual = regression_scores(
            matrix, reg_context["baseline_prediction"], cold, reg_bundle
        )
        probability = positive_probabilities(classifier, matrix)
        preference = policy_predictions(probability, cls_context)[
            "cold_user_movie_rate"
        ]
        rank_scores = {}
        rank_hashes = {}
        for name in MODEL_NAMES:
            item = rank_source["models"][name]
            bundle = trusted_bundle(rank_dir, name, item, "ranking", FEATURE_COLUMNS)
            scores = np.asarray(bundle["estimator"].predict(matrix), dtype=np.float64)
            reproduced = ranking_metrics(cohort, scores)
            for k in cutoffs:
                verify_metric_values(
                    reproduced[str(k)],
                    item["metrics"][str(k)],
                    ("ndcg", "precision", "recall"),
                )
            rank_scores[name] = scores
            rank_hashes[name] = item["artifact_sha256"]
            del bundle
    del matrix, reg_bundle, classifier
    # Regression/classification metrics used all raw validation rows. Reproduce them
    # only when candidate deduplication has not changed that evaluation population.
    if candidates == rows:
        verify_metric_values(
            regression_metrics(reg_context["rating"], residual),
            reg_selection["validation_metrics"],
            ("rmse", "mae"),
        )
        verify_metric_values(
            classification_metrics(
                values["liked"], preference, threshold=classification["threshold"]
            ),
            cls_selection["validation_metrics"],
            ("roc_auc", "log_loss", "brier_score"),
        )
    scores = derived_scores(
        values["userId"],
        cold,
        cls_context["clf_movie_rate_shrunk"],
        residual,
        preference,
        rank_scores["lightgbm_ranker"],
        rank_scores["xgboost_ranker"],
    )
    reference = max(baselines, key=lambda name: baselines[name][str(cutoff)]["ndcg"])
    baseline_vector = user_ndcg(cohort, values[reference], cutoff)
    direct_vector = user_ndcg(cohort, rank_scores["xgboost_ranker"], cutoff)
    results = {}
    for name, score in scores.items():
        metrics = ranking_metrics(cohort, score)
        per_user = user_ndcg(cohort, score, cutoff)
        if not np.isclose(per_user.mean(), metrics[str(cutoff)]["ndcg"], rtol=1e-10):
            raise ValueError("Per-user NDCG differs from the official ranking metric.")
        results[name] = {
            "metrics": metrics,
            "paired_vs_best_baseline": paired_ndcg_bootstrap(
                baseline_vector, per_user, repetitions=repetitions, seed=seed
            ),
            "paired_vs_direct_xgboost": paired_ndcg_bootstrap(
                direct_vector, per_user, repetitions=repetitions, seed=seed
            ),
            "cold_start_cohorts": cold_user_ndcg(cohort, per_user, cold),
        }
    best = max(results, key=lambda name: results[name]["metrics"][str(cutoff)]["ndcg"])
    return {
        "status": "passed",
        "task": "ranking",
        "evaluation_partition": "validation",
        "test_evaluated": False,
        "evaluation_scope": "observed held-out movie reranking, not full-catalog retrieval",
        "selection_scope": "exploratory validation comparison; no fitted fusion weights",
        "bootstrap_scope": "paired eligible-user macro NDCG; conditional on fitted models",
        **metadata,
        "cutoffs": list(cutoffs),
        "selection_metric": f"ndcg@{cutoff}",
        "baseline_smoothing": smoothing,
        "ranking_run": ranking_run,
        "cohort": cohort.diagnostics,
        "ranking_baseline_sha256": rank_hash,
        "regression_selection_sha256": digest(reg_selection_path),
        "classification_selection_sha256": digest(cls_selection_path),
        "ranking_manifest_sha256": digest(rank_path),
        "regression_artifact_sha256": reg_info["artifact_sha256"],
        "classification_artifact_sha256": cls_info["artifact_sha256"],
        "ranker_artifact_sha256": rank_hashes,
        "best_statistical_baseline": reference,
        "baselines": baselines,
        "baseline_cold_start_cohorts": cold_user_ndcg(cohort, baseline_vector, cold),
        "policies": results,
        "best_validation_policy": best,
        "elapsed_seconds": round(perf_counter() - started, 4),
        "process_peak_memory_mib": round(peak_memory_mib(), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--ranking-config", default="configs/ranking.yaml")
    parser.add_argument(
        "--classification-config", default="configs/classification.yaml"
    )
    parser.add_argument("--sample-percentage", type=int, default=10)
    parser.add_argument("--ranking-run")
    parser.add_argument("--repetitions", type=int, default=2000)
    parser.add_argument("--run-name")
    args = parser.parse_args()
    config = load_model_config(args.config)
    ranking = load_ranking_config(args.ranking_config)
    classification = load_classification_config(args.classification_config)
    name = safe_name(
        args.run_name or f"ranking_comparison_{args.sample_percentage:03d}pct"
    )
    source = safe_name(args.ranking_run or f"ranking_{args.sample_percentage:03d}pct")
    output = resolve_path(config["reports"]["directory"]) / f"{name}.json"
    if output.exists():
        raise FileExistsError(f"Report already exists: {output}")
    report = compare(
        config,
        ranking,
        classification,
        args.sample_percentage,
        source,
        args.repetitions,
    )
    write_report(report, output)
    print(f"Eligible validation users: {report['cohort']['eligible_users']:,}")
    cutoff = ranking["selection_cutoff"]
    columns = " ".join(f"NDCG@{k:02d}".rjust(9) for k in report["cutoffs"])
    print(
        f"{'Policy':34s} {columns} {'Warm@' + str(cutoff):>9s} "
        f"{'Cold@' + str(cutoff):>9s}"
    )
    ref = report["best_statistical_baseline"]
    for policy, item in {
        ref: {
            "metrics": report["baselines"][ref],
            "cold_start_cohorts": report["baseline_cold_start_cohorts"],
        },
        **report["policies"],
    }.items():
        m = item["metrics"]
        warmth = item["cold_start_cohorts"]

        def format_metric(value: float | None) -> str:
            return "N/A" if value is None else f"{value:.5f}"

        metric_columns = " ".join(
            f"{m[str(k)]['ndcg']:9.5f}" for k in report["cutoffs"]
        )
        print(
            f"{policy:34s} {metric_columns} "
            f"{format_metric(warmth['warm_users']['ndcg']):>9s} "
            f"{format_metric(warmth['cold_users']['ndcg']):>9s}"
        )
    print("\nPAIRED USER BOOTSTRAP: NDCG difference vs best statistical baseline")
    print(f"{'Policy':34s} {'Delta NDCG':>12s} {'95% CI':>24s}")
    for policy, item in report["policies"].items():
        ci = item["paired_vs_best_baseline"]
        interval = f"[{ci['ci95_lower']:.5f}, {ci['ci95_upper']:.5f}]"
        print(f"{policy:34s} {ci['delta']:12.5f} {interval:>24s}")
    print(
        json.dumps(
            {
                "status": report["status"],
                "best_validation_policy": report["best_validation_policy"],
                "best_statistical_baseline": report["best_statistical_baseline"],
                "elapsed_seconds": report["elapsed_seconds"],
                "process_peak_memory_mib": report["process_peak_memory_mib"],
                "report": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
