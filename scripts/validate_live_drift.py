"""Validate float32 reference and bounded live observer against frozen replay."""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from src.monitoring.drift import (
    ALERT,
    COHORTS,
    KEYS,
    MIN_USERS,
    SCORE,
    SCORE_COLUMNS,
    WARNING,
    align_candidates,
    compare_window,
    digest,
    fit_reference,
    parquet_arrays,
    read_json,
    require_fields,
    split_users,
    verify_artifact,
    write_json,
)
from src.monitoring.live_drift import (
    LiveDriftMonitor,
    ObservedEngine,
    load_serving_reference,
)

USERS_PER_COHORT = 32
# This is an engineering reproduction gate, not a detector threshold.
PSI_PARITY_TOLERANCE = 0.02


def load_replay(bundle_pin):
    from src.models.dataset import FEATURE_COLUMNS, load_model_config
    from src.utils.config import resolve_path

    prior_directory = resolve_path("reports/monitoring/drift_baseline_v1")
    prior_path = prior_directory / "reference.json"
    smoke_path = prior_directory / "smoke.json"
    prior, smoke = read_json(prior_path), read_json(smoke_path)
    require_fields(
        prior,
        {
            "status": "passed",
            "bundle_manifest_sha256": bundle_pin,
            "predictors": list(FEATURE_COLUMNS),
            "monitored_score": SCORE,
        },
        "Prior drift reference",
    )
    require_fields(
        smoke,
        {
            "status": "passed",
            "reference_sha256": digest(prior_path),
            "monitor_count": 65,
        },
        "Prior drift smoke",
    )
    if not smoke["acceptance"] or not all(smoke["acceptance"].values()):
        raise ValueError("Prior drift smoke failed acceptance.")
    bundle = resolve_path("models/serving/recommendiq_frozen_v1")
    if not bundle_pin or digest(bundle / "manifest.json") != bundle_pin:
        raise ValueError("Serving bundle manifest pin differs.")
    document = read_json(bundle / "manifest.json")
    require_fields(
        document,
        {
            "feature_columns": list(FEATURE_COLUMNS),
            "candidate_budget": prior["candidate_budget"],
            "query_timestamp": prior["query_timestamp"],
            "ranking_policy": "retrieval_ranker_all_users_a25",
        },
        "Frozen serving bundle",
    )
    reports = resolve_path(load_model_config()["reports"]["directory"])
    candidates = resolve_path("data/processed/features/candidates/validation_010pct")
    rankings = resolve_path("data/processed/features/recommendations/validation_010pct")
    candidate, candidate_path, candidate_hash = verify_artifact(
        candidates,
        reports / "candidate_features_010pct.json",
        "candidates.parquet",
        "candidate_artifact_sha256",
        "candidate_artifact_size_bytes",
    )
    scored, scored_path, scored_hash = verify_artifact(
        rankings,
        reports / "catalog_reranking_010pct.json",
        "ranked_candidates.parquet",
        "artifact_sha256",
        "artifact_size_bytes",
    )
    require_fields(
        prior,
        {
            "candidate_manifest_sha256": candidate_hash,
            "score_manifest_sha256": scored_hash,
            "candidate_artifact_sha256": candidate["candidate_artifact_sha256"],
            "score_artifact_sha256": scored["artifact_sha256"],
        },
        "Frozen candidate provenance",
    )
    keys = (*KEYS, *FEATURE_COLUMNS)
    features = parquet_arrays(candidate_path, keys, keys)
    score_data = parquet_arrays(
        scored_path, SCORE_COLUMNS, (*KEYS, "user_is_cold", SCORE)
    )
    left, right = align_candidates(
        features,
        score_data,
        prior["candidate_budget"],
        prior["query_timestamp"],
        candidate["query_users"],
    )
    if len(left) != candidate["candidate_rows"] or len(left) != smoke["candidate_rows"]:
        raise ValueError("Candidate total differs.")
    metadata = {name: features[name][left] for name in KEYS}
    # Match the exact model input contract (DuckDB FLOAT / numpy float32).
    columns = {
        name: features[name][left].astype(np.float32) for name in FEATURE_COLUMNS
    }
    columns[SCORE] = score_data[SCORE][right].astype(np.float64)
    del features, score_data
    users = metadata["userId"]
    cold = columns["user_is_cold"]
    reference_mask, holdout = split_users(users, cold)
    if (
        np.unique(users[reference_mask]).size
        != smoke["cohorts_reference"]["all"]["users"]
        or np.unique(users[holdout]).size != smoke["holdout"]["all"]["users"]
    ):
        raise ValueError("Reconstructed user split differs.")
    return {
        "predictors": tuple(FEATURE_COLUMNS),
        "metadata": metadata,
        "columns": columns,
        "users": users,
        "cold": cold,
        "reference_mask": reference_mask,
        "holdout": holdout,
        "prior": prior,
        "prior_sha256": digest(prior_path),
        "prior_smoke_sha256": digest(smoke_path),
        "bundle": bundle,
        "destination": resolve_path("reports/monitoring/drift_serving_v2"),
    }


def build_reference(replay, bundle_pin):
    directory = replay["destination"]
    if directory.exists():
        raise FileExistsError("Preserve existing serving drift reference.")
    columns, users, cold = replay["columns"], replay["users"], replay["cold"]
    reference = fit_reference(columns, users, cold, replay["reference_mask"])
    identity = compare_window(columns, users, cold, replay["reference_mask"], reference)
    comparison = compare_window(columns, users, cold, replay["holdout"], reference)
    checks = {
        "all_predictors_float32": all(
            columns[name].dtype == np.float32 for name in replay["predictors"]
        ),
        "ranker_scores_float64": columns[SCORE].dtype == np.float64,
        "identity_psi_zero": all(
            metric["psi"] == 0
            for cohort in COHORTS
            for metric in identity[cohort]["metrics"].values()
        ),
        "holdout_cohorts_evaluated": all(
            comparison[cohort]["status"] == "evaluated" for cohort in COHORTS
        ),
    }
    passed = all(checks.values())
    document = {
        **replay["prior"],
        "task": "float32_serving_drift_reference",
        "status": "passed" if passed else "failed",
        "predictor_dtype": "float32",
        "parent_reference_sha256": replay["prior_sha256"],
        "parent_smoke_sha256": replay["prior_smoke_sha256"],
        "bundle_manifest_sha256": bundle_pin,
        "minimum_users_per_cohort": MIN_USERS,
        "thresholds_heuristic": {"warning": WARNING, "alert": ALERT},
        "reference": reference,
    }
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix=".serving_drift_") as temp:
        pending = Path(temp) / "reference"
        pending.mkdir()
        write_json(pending / "reference.json", document)
        report = {
            "status": document["status"],
            "reference_sha256": digest(pending / "reference.json"),
            "parent_reference_sha256": replay["prior_sha256"],
            "holdout": comparison,
            "acceptance": checks,
        }
        write_json(pending / "reference_audit.json", report)
        if directory.exists():
            raise FileExistsError("Reference appeared during staging.")
        pending.rename(directory)
    print(
        json.dumps(
            {
                "status": document["status"],
                "reference_sha256": report["reference_sha256"],
                "reference_users": reference["all"]["users"],
                "holdout_users": comparison["all"]["users"],
                "holdout_status_counts": {
                    cohort: comparison[cohort]["status_counts"] for cohort in COHORTS
                },
                "acceptance": checks,
            },
            indent=2,
        )
    )
    return passed


def choose_users(replay, per_cohort=USERS_PER_COHORT):
    users, cold, holdout = replay["users"], replay["cold"], replay["holdout"]
    rng = np.random.default_rng(42)
    selected = []
    for flag in (0, 1):
        eligible = np.unique(users[holdout & (cold == flag)])
        if len(eligible) < per_cohort:
            raise ValueError("Insufficient replay users.")
        selected.extend(map(int, rng.choice(eligible, per_cohort, replace=False)))
    # Interleave warm/cold, no raw IDs are stored in reports.
    return [
        user
        for pair in zip(selected[:per_cohort], selected[per_cohort:], strict=True)
        for user in pair
    ]


def oracle(replay, user):
    from src.models.final_catalog_evaluation import score_frozen_policy

    mask = replay["users"] == user
    metadata = replay["metadata"]
    order = np.argsort(metadata["movieId"][mask], kind="stable")
    context = {name: metadata[name][mask][order] for name in KEYS}
    context["cold_flag"] = replay["cold"][mask][order].astype(np.uint8)
    raw = replay["columns"][SCORE][mask][order]
    final_order, ranks, blend = score_frozen_policy(
        context, raw, replay["prior"]["query_timestamp"]
    )
    return {
        **{name: context[name][final_order] for name in KEYS},
        "user_is_cold": context["cold_flag"][final_order],
        "recommendation_rank": ranks,
        "ranker_score": raw[final_order],
        "final_score": blend[final_order],
    }


def summarize_latency(values):
    return {
        "median_ms": round(float(np.median(values)), 4),
        "p95_ms": round(float(np.percentile(values, 95)), 4),
        "observations": len(values),
    }


def timed_query(engine, user, expected):
    from src.models.inference import verify_recommendation_parity

    started = perf_counter()
    result = engine.recommend(user, 200)
    elapsed = 1000 * (perf_counter() - started)
    return elapsed, verify_recommendation_parity(result, expected), result


def validate_live(replay, bundle_pin):
    from src.models.portable_inference import PortableRecommendationEngine

    directory = replay["destination"]
    path = directory / "local_live_smoke.json"
    if path.exists():
        raise FileExistsError("Preserve the existing local live smoke evidence.")
    audit = read_json(directory / "reference_audit.json")
    if audit["status"] != "passed" or not all(audit["acceptance"].values()):
        raise ValueError("Serving reference audit must pass first.")
    reference = load_serving_reference(
        directory / "reference.json",
        audit["reference_sha256"],
        bundle_pin,
        replay["predictors"],
    )
    require_fields(
        reference,
        {
            "parent_reference_sha256": replay["prior_sha256"],
            "parent_smoke_sha256": replay["prior_smoke_sha256"],
        },
        "Serving reference provenance",
    )
    selected = choose_users(replay)
    mask = np.isin(replay["users"], selected)
    expected = compare_window(
        replay["columns"], replay["users"], replay["cold"], mask, reference["reference"]
    )
    monitor = LiveDriftMonitor(reference["reference"], replay["predictors"])
    baseline_times, observed_times, differences = [], [], []
    print("Opening frozen portable engine; no training or model refit...", flush=True)
    with PortableRecommendationEngine.open(replay["bundle"], bundle_pin) as base:
        adapter = ObservedEngine(base, monitor)
        # Four warm-up queries on the uninstrumented engine, excluded from timers.
        for user in selected[:4]:
            base.recommend(user, 200)
        for index, user in enumerate(selected):
            expected_user = oracle(replay, user)
            # Alternate paired execution order to reduce systematic warm-up bias.
            if index % 2 == 0:
                elapsed, difference, direct_result = timed_query(
                    base, user, expected_user
                )
                observed, other_difference, observed_result = timed_query(
                    adapter, user, expected_user
                )
            else:
                observed, other_difference, observed_result = timed_query(
                    adapter, user, expected_user
                )
                elapsed, difference, direct_result = timed_query(
                    base, user, expected_user
                )
            if replace(direct_result, elapsed_ms=0.0) != replace(
                observed_result, elapsed_ms=0.0
            ):
                raise ValueError("Observer changed the exact recommendation response.")
            baseline_times.append(elapsed)
            observed_times.append(observed)
            differences.extend([difference, other_difference])
            if (index + 1) % 16 == 0:
                print(f"Verified {index + 1}/{len(selected)} paired users.", flush=True)
        before = monitor.snapshot(include_counts=True)
        for user in selected[:4]:
            adapter.recommend(user, 10)
        after = monitor.snapshot(include_counts=True)
    delta = {}
    for cohort in COHORTS:
        actual = before["cohorts"][cohort]["metrics"]
        offline = expected[cohort].get("metrics", {})
        delta[cohort] = (
            max(
                abs(actual[name]["psi"] - metric["psi"])
                for name, metric in offline.items()
            )
            if actual and set(actual) == set(offline)
            else None
        )
    # Compare live aggregate counts to independently binned held-aside values.
    # PSI tolerance allows only small numerical edge-boundary differences.
    counts = {cohort: before["cohorts"][cohort]["candidate_rows"] for cohort in COHORTS}
    histogram_rows_conserved = all(
        sum(histogram) == before["cohorts"][cohort]["candidate_rows"]
        for cohort in COHORTS
        for histogram in before["cohorts"][cohort]["counts"].values()
    )
    checks = {
        "all_paired_recommendations_match": len(differences) == 2 * len(selected),
        "all_cohorts_ready": all(
            before["cohorts"][cohort]["ready"] for cohort in COHORTS
        ),
        "full_candidate_conservation": counts
        == {
            "all": 2 * USERS_PER_COHORT * 200,
            "warm": USERS_PER_COHORT * 200,
            "cold": USERS_PER_COHORT * 200,
        },
        "per_histogram_conservation": histogram_rows_conserved,
        "no_capture_failures": before["outcomes"]["capture_error"] == 0
        and after["outcomes"]["capture_error"] == 0,
        "exact_unique_user_admission": before["outcomes"]["observed"] == len(selected),
        "duplicate_queries_not_recounted": after["outcomes"]["duplicate"]
        - before["outcomes"]["duplicate"]
        == 4
        and before["cohorts"] == after["cohorts"],
        "window_did_not_rotate": before["generation"] == after["generation"] == 1,
        "psi_matches_offline_replay": all(
            value is not None and value <= PSI_PARITY_TOLERANCE
            for value in delta.values()
        ),
    }
    passed = all(checks.values())
    normal = summarize_latency(baseline_times)
    instrumented = summarize_latency(observed_times)
    # No pass/fail timing gate until actual load/latency requirements are chosen.
    report = {
        "status": "passed" if passed else "failed",
        "task": "local_float32_live_drift_observer_smoke",
        "bundle_manifest_sha256": bundle_pin,
        "reference_sha256": audit["reference_sha256"],
        "queries_per_cohort": USERS_PER_COHORT,
        "query_users": len(selected),
        "candidate_rows": counts,
        "maximum_ranker_absolute_difference": max(differences),
        "maximum_absolute_psi_difference_by_cohort": delta,
        "psi_abs_tolerance_engineering": PSI_PARITY_TOLERANCE,
        "cohort_status_counts": {
            cohort: before["cohorts"][cohort]["status_counts"] for cohort in COHORTS
        },
        "outcomes": after["outcomes"],
        "baseline_latency": normal,
        "instrumented_latency": instrumented,
        "median_latency_overhead_ms": round(
            instrumented["median_ms"] - normal["median_ms"], 4
        ),
        "paired_median_latency_delta_ms": round(
            float(np.median(np.asarray(observed_times) - np.asarray(baseline_times))), 4
        ),
        "qualification": (
            "Local paired replay on held-aside historical queries; not online drift "
            "evidence or a concurrent HTTP load benchmark. No test labels accessed."
        ),
        "acceptance": checks,
    }
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(report, indent=2))
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build-reference", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--bundle-sha256", default=os.environ.get("RECOMMENDIQ_BUNDLE_SHA256")
    )
    args = parser.parse_args()
    replay = load_replay(args.bundle_sha256)
    passed = (
        build_reference(replay, args.bundle_sha256)
        if args.build_reference
        else validate_live(replay, args.bundle_sha256)
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
