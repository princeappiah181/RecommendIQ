"""Compare conservative retrieval-aware ranking policies without refitting models."""

import argparse
import json
from time import perf_counter
from typing import Any

import duckdb
import numpy as np
import pyarrow.parquet as pq

from src.data.ingest import sql_literal
from src.evaluation.ranking_diagnostics import (
    paired_ndcg_bootstrap,
    per_user_percentile,
)
from src.evaluation.retrieval_metrics import RetrievalAccumulator
from src.features.resources import peak_memory_mib
from src.models.baselines import matching_audit
from src.models.candidate_features import POLICY, verify_retrieval_metrics
from src.models.catalog_reranking import (
    COMPONENTS,
    FUSION,
    RETRIEVAL,
    binary_ndcg,
    checked_vector,
    evaluate_catalog,
    load_candidate_manifest,
    rank_orders,
    require_fields,
)
from src.models.collaborative_retrieval import digest
from src.models.compare_ranking import read_json
from src.models.dataset import (
    load_feature_manifest,
    load_model_config,
    quote_identifier,
    register_sample,
    register_source,
    validate_sampling,
)
from src.models.prepare import write_report
from src.models.retrieval import grouped_history
from src.utils.config import resolve_path

CUTOFFS = (5, 10, 20)
WEIGHTS = (0.10, 0.25, 0.50)
SIGNALS = ("xgboost_ranker", FUSION)
ROUTES = ("all_users", "warm_only")
SCORE_COLUMNS = (
    "userId",
    "movieId",
    "timestamp",
    "retrieval_rank",
    "user_is_cold",
    "rating_prediction",
    "preference_probability",
    "ranker_score",
    "fusion_score",
    "recommendation_rank",
)


def policy_definitions():
    """A fixed, bounded comparison; alpha is supervised-signal weight."""
    definitions = {
        RETRIEVAL: {"signal": None, "alpha": 0.0, "route": "all_users"},
    }
    for signal in SIGNALS:
        short = "ranker" if signal == "xgboost_ranker" else "fusion"
        for route in ROUTES:
            for alpha in WEIGHTS:
                key = f"retrieval_{short}_{route}_a{int(alpha * 100):02d}"
                definitions[key] = {"signal": signal, "alpha": alpha, "route": route}
    return definitions


def blend_scores(users, cold, retrieval_rank, ranker, fusion):
    """Normalize within a query and preserve exact retrieval order for gated users."""
    users = np.asarray(users)
    cold = np.asarray(cold)
    ranks = np.asarray(retrieval_rank)
    if (
        users.ndim != 1
        or not len(users)
        or cold.shape != users.shape
        or ranks.shape != users.shape
        or not np.isin(cold, (0, 1)).all()
        or np.any(ranks < 1)
        or np.any(users[1:] < users[:-1])
    ):
        raise ValueError("Invalid retrieval-aware query metadata.")
    prior = per_user_percentile(users, -ranks.astype(np.float64))
    normalized = {
        "xgboost_ranker": per_user_percentile(users, ranker),
        FUSION: per_user_percentile(users, fusion),
    }
    scores = {}
    for name, policy in policy_definitions().items():
        alpha = policy["alpha"]
        if policy["signal"] is None:
            scores[name] = prior.copy()
            continue
        signal = normalized[policy["signal"]]
        blend = (1.0 - alpha) * prior + alpha * signal
        scores[name] = (
            np.where(cold == 1, prior, blend)
            if policy["route"] == "warm_only"
            else blend
        )
    return scores


def make_orders(context, scores):
    """Use the exact catalog tie-break convention for all new score vectors."""
    users = context["userId"]
    movies = context["movieId"]
    return {
        name: np.lexsort((movies, -checked_vector(vector, len(users), name), users))
        for name, vector in scores.items()
    }


def load_scored_artifact(
    directory, reports, percentage, metadata, audit, candidate, candidate_hash
):
    """Verify the previous validated scoring run and its selection provenance."""
    manifest_path = directory / "manifest.json"
    report_path = reports / f"catalog_reranking_{percentage:03d}pct.json"
    if digest(manifest_path) != digest(report_path):
        raise ValueError("Scored artifact manifest differs from its report.")
    report = read_json(manifest_path)
    require_fields(
        report,
        {
            "status": "passed",
            "task": "catalog_reranking",
            "evaluation_partition": "validation",
            "test_evaluated": False,
            "models_refit": False,
            "sample_percentage": percentage,
            "selection_sample_percentage": 10,
            **metadata,
            "retrieval_policy": POLICY,
            "ranking_policy": FUSION,
            "candidate_manifest_sha256": candidate_hash,
            "candidate_feature_artifact_sha256": candidate["candidate_artifact_sha256"],
            "retrieval_selection_sha256": candidate["retrieval_selection_sha256"],
            "query_timestamp": candidate["query_timestamp"],
            "candidate_budget": candidate["candidate_budget"],
            "candidate_rows": candidate["candidate_rows"],
            "query_users": audit["partitions"]["validation"]["sample_users"],
            "full_budget_recall_reproduced": True,
            "artifact": "ranked_candidates.parquet",
            "artifact_columns": list(SCORE_COLUMNS),
            "targets_in_scored_artifact": [],
        },
        "Scored candidate manifest",
    )
    for name in ("regression", "classification", "ranking"):
        if (
            digest(reports / f"{name}_selection.json")
            != report["selection_sha256"][name]
        ):
            raise ValueError(f"{name} selection changed after candidate scoring.")
    if (
        digest(reports / "ranking_comparison_010pct.json")
        != report["comparison_report_sha256"]
    ):
        raise ValueError("Ranking comparison changed after candidate scoring.")
    path = directory / report["artifact"]
    if (
        digest(path) != report["artifact_sha256"]
        or path.stat().st_size != report["artifact_size_bytes"]
    ):
        raise ValueError("Scored candidate artifact checksum or size differs.")
    return report, path, digest(manifest_path)


def load_scored_vectors(path, report):
    """Read only persisted inference scores; reconstruct and check previous ordering."""
    table = pq.read_table(path)
    if (
        tuple(table.column_names) != SCORE_COLUMNS
        or table.num_rows != report["candidate_rows"]
    ):
        raise ValueError("Scored Parquet schema or row count differs.")
    if any(table[name].null_count for name in SCORE_COLUMNS):
        raise ValueError("Scored candidate artifact contains nulls.")
    values = {
        name: checked_vector(
            table[name].combine_chunks().to_numpy(zero_copy_only=False),
            table.num_rows,
            name,
        )
        for name in SCORE_COLUMNS
    }
    for name in (
        "userId",
        "movieId",
        "timestamp",
        "retrieval_rank",
        "user_is_cold",
        "recommendation_rank",
    ):
        if not np.issubdtype(values[name].dtype, np.integer):
            raise ValueError(f"Unexpected metadata data type: {name}")
    if (
        np.any(values["userId"] <= 0)
        or np.any(values["movieId"] <= 0)
        or np.any(
            (values["rating_prediction"] < 0.5) | (values["rating_prediction"] > 5.0)
        )
        or np.any(
            (values["preference_probability"] < 0.0)
            | (values["preference_probability"] > 1.0)
        )
        or np.any((values["fusion_score"] < 0.0) | (values["fusion_score"] > 1.0))
    ):
        raise ValueError("Scored candidate bounds differ from inference contract.")
    order = np.lexsort((values["movieId"], values["userId"]))
    values = {name: vector[order] for name, vector in values.items()}
    context = {
        "userId": values["userId"],
        "movieId": values["movieId"],
        "timestamp": values["timestamp"],
        "retrieval_rank": values["retrieval_rank"],
        "cold_flag": values["user_is_cold"],
    }
    scores = {
        RETRIEVAL: -values["retrieval_rank"].astype(np.float64),
        COMPONENTS[0]: values["rating_prediction"],
        COMPONENTS[1]: values["preference_probability"],
        COMPONENTS[2]: values["ranker_score"],
        FUSION: values["fusion_score"],
    }
    reconstructed = sum(
        per_user_percentile(context["userId"], scores[name]) for name in COMPONENTS
    ) / len(COMPONENTS)
    if not np.allclose(reconstructed, scores[FUSION], rtol=0.0, atol=1e-12):
        raise ValueError("Persisted supervised fusion cannot be reconstructed.")
    grouped = rank_orders(
        context,
        scores,
        report["candidate_budget"],
        report["query_users"],
        report["query_timestamp"],
    )
    _, _, sizes, orders = grouped
    expected_ranks = (
        np.arange(len(order)) - np.repeat(np.cumsum(sizes) - sizes, sizes) + 1
    )
    if not np.array_equal(
        values["recommendation_rank"][orders[FUSION]], expected_ranks
    ):
        raise ValueError("Persisted supervised recommendation rank differs.")
    return context, scores, grouped


def stratified_validation_split(users, warm, seed):
    """Disjoint deterministic screen and confirmation halves, stratified by cohort."""
    users = np.asarray(users)
    warm = np.asarray(warm, dtype=bool)
    if (
        users.ndim != 1
        or warm.shape != users.shape
        or len(users) < 4
        or len(np.unique(users)) != len(users)
        or np.any(users[1:] <= users[:-1])
    ):
        raise ValueError("Invalid eligible-user population for validation split.")
    rng = np.random.default_rng(seed)
    screening = np.zeros(len(users), dtype=bool)
    for mask in (warm, ~warm):
        indices = np.flatnonzero(mask)
        shuffled = rng.permutation(indices)
        screening[shuffled[: len(shuffled) // 2]] = True
    confirmation = ~screening
    if screening.sum() < 2 or confirmation.sum() < 2:
        raise ValueError("Insufficient eligible users in validation halves.")
    return screening, confirmation


def evaluate_family(context, grouped, orders, catalog, history, truth, budget):
    """Evaluate fixed-policy catalog lists and retain matched eligible-user vectors."""
    unique, starts, sizes, _ = grouped
    if set(map(int, unique)) != set(truth):
        raise ValueError("Candidate and validation query populations differ.")
    if set(orders) != set(policy_definitions()):
        raise ValueError("Retrieval-aware policy inventory differs.")
    catalog_set = set(map(int, catalog))
    empty = np.array([], dtype=catalog.dtype)
    methods = {
        name: RetrievalAccumulator((*CUTOFFS, budget), catalog) for name in orders
    }
    vectors = {name: {k: [] for k in CUTOFFS} for name in orders}
    recall10 = {name: [] for name in orders}
    eligible_users = []
    warm_flags = []
    for user, start, size in zip(unique, starts, sizes, strict=True):
        user = int(user)
        end = start + size
        seen = set(map(int, history.get(user, (empty, empty))[0]))
        movies, labels = truth[user]
        novel = set(map(int, movies[labels == 1])) - seen
        known = novel & catalog_set
        warm = bool(seen)
        if int(not warm) != int(context["cold_flag"][start]):
            raise ValueError("Candidate user cohort differs from training history.")
        if known:
            eligible_users.append(user)
            warm_flags.append(warm)
        for name, order in orders.items():
            indices = order[start:end]
            if not np.array_equal(np.sort(indices), np.arange(start, end)):
                raise ValueError("Retrieval-aware ranking changed the candidate pool.")
            items = context["movieId"][indices]
            methods[name].update(items, known, novel, seen=seen, cold=not warm)
            if known:
                for cutoff in CUTOFFS:
                    vectors[name][cutoff].append(binary_ndcg(items, known, cutoff))
                recall10[name].append(len(known.intersection(items[:10])) / len(known))

    warm = np.array(warm_flags, dtype=bool)
    users = np.array(eligible_users, dtype=np.int64)
    if len(users) < 4:
        raise ValueError("Insufficient eligible users.")
    vectors = {
        name: {k: np.array(values, dtype=np.float64) for k, values in cut.items()}
        for name, cut in vectors.items()
    }
    recall10 = {name: np.array(v, dtype=np.float64) for name, v in recall10.items()}

    def mean(values):
        return float(values.mean()) if len(values) else None

    results = {}
    for name, accumulator in methods.items():
        result = accumulator.report()
        for cutoff in CUTOFFS:
            ndcg = vectors[name][cutoff]
            result["metrics"][str(cutoff)].update(
                {
                    "ndcg_known_macro": mean(ndcg),
                    "warm_ndcg_known_macro": mean(ndcg[warm]),
                    "cold_ndcg_known_macro": mean(ndcg[~warm]),
                }
            )
        results[name] = result

    for name in orders:
        if (
            results[name]["metrics"][str(budget)]
            != results[RETRIEVAL]["metrics"][str(budget)]
        ):
            raise ValueError("Full-budget recall changed during score blending.")
    return results, users, warm, vectors, recall10


def choose_conservative_policy(users, warm, vectors, recall10, repetitions, seed):
    """Screen on one user half and confirm only its winner against retrieval order."""
    screening, confirmation = stratified_validation_split(users, warm, seed)
    if set(vectors) != set(recall10) or RETRIEVAL not in vectors:
        raise ValueError("Incomplete matched policy metrics.")
    base = vectors[RETRIEVAL][10]
    base_recall = recall10[RETRIEVAL]
    summary = {}
    for name, by_cutoff in vectors.items():
        ndcg = np.asarray(by_cutoff[10])
        recall = np.asarray(recall10[name])
        if (
            ndcg.shape != base.shape
            or recall.shape != base.shape
            or not np.isfinite(ndcg).all()
            or not np.isfinite(recall).all()
        ):
            raise ValueError("Policy metric vectors are not aligned.")
        summary[name] = {
            "screen_ndcg": float(ndcg[screening].mean()),
            "screen_delta": float((ndcg - base)[screening].mean()),
            "confirm_ndcg": float(ndcg[confirmation].mean()),
            "confirm_delta": float((ndcg - base)[confirmation].mean()),
            "confirm_recall_delta": float((recall - base_recall)[confirmation].mean()),
            "all_users_delta": float((ndcg - base).mean()),
        }
    # Retrieval is listed first and wins exact ties. The finite family is fixed.
    winner = max(summary, key=lambda name: summary[name]["screen_ndcg"])
    if summary[winner]["screen_delta"] <= 1e-12:
        winner = RETRIEVAL
    evidence = None
    selected = RETRIEVAL
    if winner != RETRIEVAL:
        evidence = paired_ndcg_bootstrap(
            base[confirmation],
            vectors[winner][10][confirmation],
            repetitions=repetitions,
            seed=seed,
        )
        if (
            evidence["ci95_lower"] > 0.0
            and summary[winner]["confirm_recall_delta"] >= -1e-12
        ):
            selected = winner
    return {
        "screening_users": int(screening.sum()),
        "confirmation_users": int(confirmation.sum()),
        "screening_warm_users": int((screening & warm).sum()),
        "confirmation_warm_users": int((confirmation & warm).sum()),
        "screen_winner": winner,
        "confirmation_bootstrap": evidence,
        "recommended_policy": selected,
        "policy_summaries": summary,
        "decision_rule": (
            "highest screening macro NDCG@10; promote only if held-aside validation "
            "confirmation paired CI lower bound > 0 and recall@10 does not decrease"
        ),
        "qualification": "within-validation stability check, not independent test evidence",
    }


def run(percentage: int, repetitions: int) -> dict[str, Any]:
    started = perf_counter()
    config = load_model_config()
    seed = config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    if percentage not in (1, 10) or repetitions < 100:
        raise ValueError("Use a verified 1% or 10% run and at least 100 repetitions.")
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
    run_name = f"validation_{percentage:03d}pct"
    candidate_dir = resolve_path("data/processed/features/candidates") / run_name
    scored_dir = resolve_path("data/processed/features/recommendations") / run_name
    candidate, _, candidate_hash = load_candidate_manifest(
        candidate_dir, reports, percentage, metadata, audit
    )
    source, scored_path, scored_hash = load_scored_artifact(
        scored_dir, reports, percentage, metadata, audit, candidate, candidate_hash
    )
    report_path = reports / f"retrieval_aware_reranking_{percentage:03d}pct.json"
    if report_path.exists():
        raise FileExistsError(
            "Retrieval-aware report already exists; preserve it first."
        )
    print(
        "Verifying previously scored candidates; no models will be predicted or refit.",
        flush=True,
    )
    context, prior_scores, grouped = load_scored_vectors(scored_path, source)
    scores = blend_scores(
        context["userId"],
        context["cold_flag"],
        context["retrieval_rank"],
        prior_scores[COMPONENTS[2]],
        prior_scores[FUSION],
    )
    orders = make_orders(context, scores)
    if not np.array_equal(orders[RETRIEVAL], grouped[3][RETRIEVAL]):
        raise ValueError("Normalized retrieval rank changed baseline order.")
    # Score-only policy definitions and all orders are complete before loading truth.
    print(
        f"Evaluating {len(orders)} fixed ranking policies on identical candidates...",
        flush=True,
    )
    with duckdb.connect(
        config={
            "threads": config["resources"]["threads"],
            "memory_limit": config["resources"]["memory_limit"],
        }
    ) as connection:
        train = register_source(connection, root, manifest, "train")
        train_rows, train_end = connection.execute(f"""
            SELECT COUNT(*), MAX(timestamp) FROM {quote_identifier(train)}
        """).fetchall()[0]
        if (
            train_rows != candidate["training_rows"]
            or train_end != candidate["train_max_timestamp"]
        ):
            raise ValueError("Training data differs from the fixed candidate snapshot.")
        catalog = np.asarray(
            connection.execute(f"""
            SELECT DISTINCT movieId FROM {quote_identifier(train)} ORDER BY movieId
        """).fetchnumpy()["movieId"]
        )
        if len(catalog) != source["training_catalog_movies"]:
            raise ValueError("Training-known catalog inventory differs.")
        connection.execute(f"""
            CREATE TEMP VIEW scored_input AS
            SELECT userId FROM read_parquet({sql_literal(str(scored_path))})
        """)
        history = grouped_history(
            connection.execute(f"""
            SELECT t.userId, t.movieId, ARG_MAX(t.liked, t.timestamp) AS liked
            FROM {quote_identifier(train)} t
            JOIN (SELECT DISTINCT userId FROM scored_input) q USING (userId)
            GROUP BY t.userId, t.movieId ORDER BY t.userId, t.movieId
        """).fetchnumpy()
        )
        register_source(connection, root, manifest, "validation")
        validation = register_sample(connection, "validation", percentage, seed)
        count, start = connection.execute(f"""
            SELECT COUNT(*), MIN(timestamp) FROM {quote_identifier(validation)}
        """).fetchall()[0]
        if (
            count != audit["partitions"]["validation"]["sample_rows"]
            or start is None
            or start <= train_end
        ):
            raise ValueError("Validation count or temporal boundary differs.")
        truth = grouped_history(
            connection.execute(f"""
            SELECT userId, movieId, ARG_MAX(liked, timestamp) AS liked
            FROM {quote_identifier(validation)}
            GROUP BY userId, movieId ORDER BY userId, movieId
        """).fetchnumpy()
        )

    budget = candidate["candidate_budget"]
    prior, _ = evaluate_catalog(
        context, grouped, catalog, history, truth, CUTOFFS, budget, repetitions, seed
    )
    if prior != source["methods"]:
        raise ValueError("Previous catalog reranking metrics could not be reproduced.")
    results, users, warm, vectors, recall10 = evaluate_family(
        context, grouped, orders, catalog, history, truth, budget
    )
    verify_retrieval_metrics(
        {
            **results[RETRIEVAL],
            "metrics": {str(budget): results[RETRIEVAL]["metrics"][str(budget)]},
        },
        candidate["retrieval_metrics"],
        budget,
    )
    for k in CUTOFFS:
        for metric in (
            "ndcg_known_macro",
            "recall_known_macro",
            "recall_all_novel_macro",
        ):
            if not np.isclose(
                results[RETRIEVAL]["metrics"][str(k)][metric],
                prior[RETRIEVAL]["metrics"][str(k)][metric],
                atol=1e-12,
                rtol=0.0,
            ):
                raise ValueError(
                    "New policy evaluation baseline differs from the prior run."
                )
    decision = choose_conservative_policy(
        users, warm, vectors, recall10, repetitions, seed
    )
    report = {
        "status": "passed",
        "task": "retrieval_aware_reranking",
        "evaluation_partition": "validation",
        "test_evaluated": False,
        "models_refit": False,
        "sample_percentage": percentage,
        **metadata,
        "selection_eligible": percentage == 10,
        "policy_selection_written": False,
        "candidate_rows": candidate["candidate_rows"],
        "query_users": candidate["query_users"],
        "candidate_budget": budget,
        "query_timestamp": candidate["query_timestamp"],
        "candidate_manifest_sha256": candidate_hash,
        "scored_manifest_sha256": scored_hash,
        "scored_artifact_sha256": source["artifact_sha256"],
        "retrieval_selection_sha256": candidate["retrieval_selection_sha256"],
        "ranking_selection_sha256": source["selection_sha256"]["ranking"],
        "source_selection_sha256": source["selection_sha256"],
        "policy_definitions": policy_definitions(),
        "cutoffs": list(CUTOFFS),
        "prior_methods_reproduced": True,
        "full_budget_recall_reproduced": True,
        "metrics": results,
        "validation_decision": decision,
        "elapsed_seconds": round(perf_counter() - started, 4),
        "process_peak_memory_mib": round(peak_memory_mib(), 4),
    }
    write_report(report, report_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-percentage", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=2000)
    args = parser.parse_args()
    report = run(args.sample_percentage, args.repetitions)
    decision = report["validation_decision"]
    print("\nRETRIEVAL-AWARE VALIDATION @ 10")
    print(
        f"{'Policy':43s} {'NDCG':>8s} {'Recall':>8s} {'Warm':>8s} {'Cold':>8s} {'Screen d':>9s} {'Confirm d':>9s}"
    )
    for name, result in report["metrics"].items():
        m = result["metrics"]["10"]
        d = decision["policy_summaries"][name]
        print(
            f"{name:43s} {m['ndcg_known_macro']:8.5f} {m['recall_known_macro']:8.5f} "
            f"{m['warm_ndcg_known_macro']:8.5f} {m['cold_ndcg_known_macro']:8.5f} "
            f"{d['screen_delta']:+9.5f} {d['confirm_delta']:+9.5f}"
        )
    print("\nVALIDATION DECISION")
    summary = {
        key: value for key, value in decision.items() if key != "policy_summaries"
    }
    summary.update(
        {
            "sample_percentage": report["sample_percentage"],
            "selection_eligible": report["selection_eligible"],
            "prior_methods_reproduced": report["prior_methods_reproduced"],
            "full_budget_recall_reproduced": report["full_budget_recall_reproduced"],
            "elapsed_seconds": report["elapsed_seconds"],
            "process_peak_memory_mib": report["process_peak_memory_mib"],
        }
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
