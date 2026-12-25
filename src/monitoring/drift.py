"""Build and exercise a label-free, cohort-stratified serving drift baseline."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

KEYS = ("userId", "movieId", "timestamp", "retrieval_rank")
SCORE_COLUMNS = (
    *KEYS,
    "user_is_cold",
    "rating_prediction",
    "preference_probability",
    "ranker_score",
    "fusion_score",
    "recommendation_rank",
)
SCORE = "ranker_score"
COHORTS = ("all", "warm", "cold")
SEED = 42
MIN_USERS = 30
EPSILON = 1e-6
WARNING = 0.10
ALERT = 0.25


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_fields(document, expected, label):
    if any(document.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{label} contract differs.")


def finite_vector(values):
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or len(vector) == 0 or not np.isfinite(vector).all():
        raise ValueError("Drift inputs must be nonempty finite numeric vectors.")
    return vector


def histogram_counts(values, definition):
    values = finite_vector(values)
    edges = np.asarray(definition["edges"], dtype=np.float64)
    if definition["kind"] == "categorical":
        positions = np.searchsorted(edges, values)
        clipped = np.minimum(positions, len(edges) - 1)
        known = (positions < len(edges)) & (edges[clipped] == values)
        indices = np.where(known, positions, len(edges))
    elif definition["kind"] == "quantile":
        indices = 1 + np.searchsorted(edges, values, side="right")
        indices = np.where(values < definition["minimum"], 0, indices)
        indices = np.where(values > definition["maximum"], len(edges) + 2, indices)
        return np.bincount(indices, minlength=len(edges) + 3)
    else:
        raise ValueError("Unknown drift histogram kind.")
    return np.bincount(indices, minlength=len(edges) + 1)


def fit_histogram(values):
    vector = finite_vector(values)
    unique = np.unique(vector)
    if len(unique) <= 20:
        kind = "categorical"
        edges = unique
    else:
        kind = "quantile"
        edges = np.unique(np.quantile(vector, np.arange(1, 10) / 10))
        # Extreme equality from heavily tied quantiles can create empty bins.
        edges = edges[(edges > vector.min()) & (edges < vector.max())]
    definition = {
        "kind": kind,
        "edges": edges.tolist(),
        "minimum": float(vector.min()),
        "maximum": float(vector.max()),
    }
    definition["counts"] = histogram_counts(vector, definition).tolist()
    return definition


def psi(reference_counts, current_counts):
    reference = np.asarray(reference_counts, dtype=np.float64)
    current = np.asarray(current_counts, dtype=np.float64)
    if (
        reference.ndim != 1
        or reference.shape != current.shape
        or not np.isfinite(reference).all()
        or not np.isfinite(current).all()
        or (reference < 0).any()
        or (current < 0).any()
        or reference.sum() <= 0
        or current.sum() <= 0
    ):
        raise ValueError("Invalid drift histogram counts.")
    # Smooth probability proportions, not counts, to preserve size invariance.
    p = reference / reference.sum() + EPSILON
    q = current / current.sum() + EPSILON
    p /= p.sum()
    q /= q.sum()
    return float(max(0.0, np.sum((q - p) * np.log(q / p))))


def drift_status(value):
    if value >= ALERT:
        return "alert"
    if value >= WARNING:
        return "warning"
    return "stable"


def compare_histogram(values, definition):
    vector = finite_vector(values)
    counts = histogram_counts(vector, definition)
    value = psi(definition["counts"], counts)
    outside = (vector < definition["minimum"]) | (vector > definition["maximum"])
    # Report the out-of-reference-range fraction separately, including constants.
    return {
        "psi": value,
        "status": drift_status(value),
        "out_of_reference_range_fraction": float(outside.mean()),
        "unknown_category_fraction": (
            float(counts[-1] / len(vector))
            if definition["kind"] == "categorical"
            else None
        ),
    }


def split_users(users, cold, seed=SEED):
    """Stratify by user (not candidate row), then split within each cohort."""
    users = np.asarray(users)
    cold = np.asarray(cold)
    if users.ndim != 1 or users.shape != cold.shape or not np.isin(cold, (0, 1)).all():
        raise ValueError("Invalid user/cohort arrays.")
    unique, first, inverse = np.unique(users, return_index=True, return_inverse=True)
    flags = cold[first]
    if not np.array_equal(cold, flags[inverse]):
        raise ValueError("A user appears in multiple cohorts.")
    rng = np.random.default_rng(seed)
    reference = np.zeros(len(unique), dtype=bool)
    for flag in (0, 1):
        indices = rng.permutation(np.flatnonzero(flags == flag))
        if len(indices) < 2 * MIN_USERS:
            raise ValueError("Insufficient users for a disjoint cohort split.")
        reference[indices[: len(indices) // 2]] = True
    return reference[inverse], ~reference[inverse]


def cohort_mask(window, cold, cohort):
    if cohort == "all":
        return window
    if cohort not in COHORTS:
        raise ValueError("Unknown cohort.")
    return window & (cold == int(cohort == "cold"))


def cohort_inventory(users, cold, mask):
    selected = users[mask]
    return {
        "users": int(np.unique(selected).size),
        "rows": int(mask.sum()),
        "cold_user_fraction": float(cold[mask].mean()) if mask.any() else None,
    }


def fit_reference(columns, users, cold, window):
    reference = {}
    for cohort in COHORTS:
        mask = cohort_mask(window, cold, cohort)
        inventory = cohort_inventory(users, cold, mask)
        if inventory["users"] < MIN_USERS:
            raise ValueError("Insufficient reference users.")
        reference[cohort] = {
            **inventory,
            "histograms": {
                name: fit_histogram(values[mask]) for name, values in columns.items()
            },
        }
    return reference


def compare_window(columns, users, cold, window, reference, shifts=None):
    results = {}
    shifts = shifts or {}
    for cohort in COHORTS:
        mask = cohort_mask(window, cold, cohort)
        inventory = cohort_inventory(users, cold, mask)
        if inventory["users"] < MIN_USERS:
            results[cohort] = {**inventory, "status": "insufficient_users"}
            continue
        definitions = reference[cohort]["histograms"]
        metrics = {}
        for name, values in columns.items():
            vector = values[mask]
            if name in shifts:
                vector = np.full(len(vector), shifts[name], dtype=np.float64)
            metrics[name] = compare_histogram(vector, definitions[name])
        counts = {
            state: sum(item["status"] == state for item in metrics.values())
            for state in ("stable", "warning", "alert")
        }
        results[cohort] = {
            **inventory,
            "status": "evaluated",
            "status_counts": counts,
            "metrics": metrics,
        }
    return results


def verify_artifact(directory, report_path, artifact, hash_key, size_key):
    manifest_path = directory / "manifest.json"
    if digest(manifest_path) != digest(report_path):
        raise ValueError("Artifact manifest and saved report differ.")
    document = read_json(manifest_path)
    path = directory / artifact
    require_fields(document, {"artifact": artifact}, "Artifact")
    if digest(path) != document[hash_key] or path.stat().st_size != document[size_key]:
        raise ValueError("Frozen artifact content or size changed.")
    return document, path, digest(manifest_path)


def parquet_arrays(path, schema, selected):
    file = pq.ParquetFile(path)
    if tuple(file.schema_arrow.names) != tuple(schema):
        raise ValueError("Unexpected columns in frozen label-free artifact.")
    table = file.read(columns=list(selected))
    result = {}
    for name in selected:
        column = table[name].combine_chunks()
        if column.null_count:
            raise ValueError("Null in monitoring input.")
        values = column.to_numpy(zero_copy_only=False)
        finite_vector(values)
        result[name] = values
    return result


def align_candidates(features, scored, budget, timestamp, expected_users):
    """Require one full, uniquely keyed candidate list per user in both inputs."""
    if not isinstance(budget, int) or isinstance(budget, bool):
        raise TypeError("Candidate budget must be an integer.")
    if budget < 1:
        raise ValueError("Invalid candidate budget.")
    orders = []
    for arrays in (features, scored):
        users = arrays["userId"]
        ranks = arrays["retrieval_rank"]
        order = np.lexsort((ranks, users))
        grouped, first, counts = np.unique(
            users[order], return_index=True, return_counts=True
        )
        if (
            len(grouped) != expected_users
            or not np.all(counts == budget)
            or not np.array_equal(
                ranks[order], np.tile(np.arange(1, budget + 1), len(grouped))
            )
            or not np.all(arrays["timestamp"] == timestamp)
            or not np.isin(arrays["user_is_cold"], (0, 1)).all()
            or not np.array_equal(
                arrays["user_is_cold"][order],
                np.repeat(arrays["user_is_cold"][order][first], budget),
            )
        ):
            raise ValueError("Invalid candidate inventory or cohort.")
        pair_order = np.lexsort((arrays["movieId"], users))
        if np.any(
            (np.diff(users[pair_order]) == 0)
            & (np.diff(arrays["movieId"][pair_order]) == 0)
        ):
            raise ValueError("Duplicate user/movie candidates.")
        orders.append(order)
    left, right = orders
    for name in (*KEYS, "user_is_cold"):
        if not np.array_equal(features[name][left], scored[name][right]):
            raise ValueError("Feature and score candidate keys or cohorts differ.")
    return left, right


def write_json(path, document):
    path.write_text(
        json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def run(bundle_pin):
    from src.models.dataset import FEATURE_COLUMNS, load_model_config
    from src.utils.config import resolve_path

    started = perf_counter()
    config = load_model_config()
    reports = resolve_path(config["reports"]["directory"])
    root = resolve_path("data/processed/features")
    output = resolve_path("reports/monitoring/drift_baseline_v1")
    if output.exists():
        raise FileExistsError(
            "Preserve the existing drift baseline; refusing replacement."
        )
    bundle = resolve_path("models/serving/recommendiq_frozen_v1/manifest.json")
    if not bundle_pin or digest(bundle) != bundle_pin:
        raise ValueError("The frozen serving bundle manifest pin must match.")
    serving = read_json(bundle)
    require_fields(
        serving,
        {
            "status": "passed",
            "bundle_version": "1.0.0",
            "feature_columns": list(FEATURE_COLUMNS),
            "retrieval_policy": "rrf_dot_popularity_cosine",
            "ranking_policy": "retrieval_ranker_all_users_a25",
            "candidate_budget": 200,
        },
        "Serving bundle",
    )
    observability_path = reports / "observability_smoke.json"
    observability = read_json(observability_path)
    require_fields(
        observability,
        {
            "status": "passed",
            "bundle_manifest_sha256": bundle_pin,
        },
        "Observability evidence",
    )
    if not observability["acceptance"] or not all(observability["acceptance"].values()):
        raise ValueError("Observability smoke has failed acceptance checks.")
    candidate, candidate_path, candidate_hash = verify_artifact(
        root / "candidates/validation_010pct",
        reports / "candidate_features_010pct.json",
        "candidates.parquet",
        "candidate_artifact_sha256",
        "candidate_artifact_size_bytes",
    )
    scored, scored_path, scored_hash = verify_artifact(
        root / "recommendations/validation_010pct",
        reports / "catalog_reranking_010pct.json",
        "ranked_candidates.parquet",
        "artifact_sha256",
        "artifact_size_bytes",
    )
    provenance = serving["provenance"]
    shared = {
        "status": "passed",
        "evaluation_partition": "validation",
        "test_evaluated": False,
        "sample_percentage": 10,
        "candidate_budget": serving["candidate_budget"],
        "query_timestamp": serving["query_timestamp"],
        "feature_manifest_sha256": provenance["feature_manifest_sha256"],
        "retrieval_selection_sha256": provenance["retrieval_selection_sha256"],
    }
    require_fields(
        candidate,
        {
            **shared,
            "policy": serving["retrieval_policy"],
            "feature_columns": list(FEATURE_COLUMNS),
            "factor_artifact_sha256": provenance["factor_artifact_sha256"],
            "movie_metadata_sha256": provenance["movie_metadata_sha256"],
            "predictor_count": 64,
            "targets_in_candidate_artifact": [],
            "retrieval_metrics_reproduced": True,
        },
        "Candidate manifest",
    )
    require_fields(
        scored,
        {
            **shared,
            "retrieval_policy": serving["retrieval_policy"],
            "models_refit": False,
            "candidate_manifest_sha256": candidate_hash,
            "candidate_feature_artifact_sha256": candidate["candidate_artifact_sha256"],
            "candidate_rows": candidate["candidate_rows"],
            "query_users": candidate["query_users"],
            "targets_in_scored_artifact": [],
            "artifact_columns": list(SCORE_COLUMNS),
        },
        "Score manifest",
    )
    if (
        not candidate["observed_feature_parity"]["passed"]
        or scored["model_artifact_sha256"]["xgboost_ranker"]
        != provenance["ranker_artifact_sha256"]
        or scored["model_manifest_sha256"]["ranking"]
        != provenance["ranker_manifest_sha256"]
    ):
        raise ValueError("Frozen candidate parity or ranker provenance differs.")
    print(
        "Reading verified label-free validation candidate and ranker exports...",
        flush=True,
    )
    candidate_columns = (*KEYS, *FEATURE_COLUMNS)
    features = parquet_arrays(candidate_path, candidate_columns, candidate_columns)
    scores = parquet_arrays(scored_path, SCORE_COLUMNS, (*KEYS, "user_is_cold", SCORE))
    budget = candidate["candidate_budget"]
    left, right = align_candidates(
        features, scores, budget, candidate["query_timestamp"], candidate["query_users"]
    )
    if len(left) != candidate["candidate_rows"]:
        raise ValueError("Candidate row count differs from manifest.")
    users = features["userId"][left]
    cold = features["user_is_cold"][left]
    columns = {name: features[name][left] for name in FEATURE_COLUMNS}
    columns[SCORE] = scores[SCORE][right]
    del features, scores
    reference_mask, holdout_mask = split_users(users, cold)
    print("Fitting disjoint, stratified reference histograms...", flush=True)
    reference = fit_reference(columns, users, cold, reference_mask)
    identity = compare_window(columns, users, cold, reference_mask, reference)
    holdout = compare_window(columns, users, cold, holdout_mask, reference)
    cold_mix = compare_window(
        columns, users, cold, holdout_mask & (cold == 1), reference
    )
    shifts = {
        name: float(finite_vector(columns[name]).max() + 1.0)
        for name in ("movie_mean_rating", SCORE)
    }
    shifted = compare_window(columns, users, cold, holdout_mask, reference, shifts)
    checks = {
        "all_65_inputs_monitored": len(columns) == 65,
        "disjoint_user_partitions": not np.intersect1d(
            users[reference_mask], users[holdout_mask]
        ).size,
        "all_candidate_rows_conserved": bool(np.all(reference_mask ^ holdout_mask)),
        "identity_psi_zero": all(
            item["psi"] == 0.0
            for cohort in COHORTS
            for item in identity[cohort]["metrics"].values()
        ),
        "all_holdout_cohorts_evaluated": all(
            holdout[cohort]["status"] == "evaluated" for cohort in COHORTS
        ),
        "cold_mix_detected": cold_mix["all"]["metrics"]["user_is_cold"]["status"]
        == "alert",
        "absent_warm_cohort_not_scored": cold_mix["warm"]["status"]
        == "insufficient_users",
        "cold_cohort_unchanged_by_mix": cold_mix["cold"] == holdout["cold"],
        "synthetic_feature_shift_detected": all(
            shifted[cohort]["metrics"]["movie_mean_rating"]["status"] == "alert"
            for cohort in COHORTS
        ),
        "synthetic_score_shift_detected": all(
            shifted[cohort]["metrics"][SCORE]["status"] == "alert" for cohort in COHORTS
        ),
    }
    baseline = {
        "status": "passed" if all(checks.values()) else "failed",
        "task": "label_free_candidate_drift_reference",
        "source": "frozen 10% validation candidate features and XGBoost ranker scores",
        "scope": "full 200-candidate lists; candidate-row weighted within user cohorts",
        "bundle_manifest_sha256": bundle_pin,
        "observability_smoke_sha256": digest(observability_path),
        "candidate_manifest_sha256": candidate_hash,
        "score_manifest_sha256": scored_hash,
        "candidate_artifact_sha256": candidate["candidate_artifact_sha256"],
        "score_artifact_sha256": scored["artifact_sha256"],
        "query_timestamp": candidate["query_timestamp"],
        "candidate_budget": budget,
        "predictors": list(FEATURE_COLUMNS),
        "monitored_score": SCORE,
        "seed": SEED,
        "minimum_users_per_cohort": MIN_USERS,
        "psi_epsilon": EPSILON,
        "thresholds_heuristic": {"warning": WARNING, "alert": ALERT},
        "reference": reference,
        "labels_or_test_interactions_accessed": False,
        "models_refit": False,
    }
    report = {
        "status": baseline["status"],
        "reference_kind": baseline["task"],
        "cohorts_reference": {
            c: cohort_inventory(users, cold, cohort_mask(reference_mask, cold, c))
            for c in COHORTS
        },
        "candidate_rows": len(users),
        "query_users": int(np.unique(users).size),
        "monitor_count": len(columns),
        "identity": identity,
        "holdout": holdout,
        "cold_mix": cold_mix,
        "synthetic_feature_and_score_shift": shifted,
        "acceptance": checks,
        "qualification": (
            "Offline label-free replay, not online telemetry or independent evidence of "
            "production drift. Holdout warnings are reported, not suppressed. Injected "
            "feature and score values are synthetic detector tests, not reranker outputs."
        ),
        "elapsed_seconds": round(perf_counter() - started, 4),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".drift_") as staging:
        pending = Path(staging) / "results"
        pending.mkdir()
        write_json(pending / "reference.json", baseline)
        report["reference_sha256"] = digest(pending / "reference.json")
        write_json(pending / "smoke.json", report)
        if output.exists():
            raise FileExistsError("Drift baseline appeared during staging.")
        pending.rename(output)
    for scenario, result in (
        ("holdout", holdout),
        ("cold_mix", cold_mix),
        ("synthetic_shift", shifted),
    ):
        print(f"\n{scenario.upper()}")
        for cohort in COHORTS:
            record = result[cohort]
            print(
                f"{cohort:5s}: {record['users']} users; {record.get('status_counts', record['status'])}"
            )
    print(
        json.dumps(
            {
                "status": report["status"],
                "query_users": report["query_users"],
                "candidate_rows": report["candidate_rows"],
                "monitored_distributions": report["monitor_count"],
                "reference_users": reference["all"]["users"],
                "holdout_users": holdout["all"]["users"],
                "acceptance": checks,
                "elapsed_seconds": report["elapsed_seconds"],
                "report": str(output / "smoke.json"),
            },
            indent=2,
        )
    )
    return all(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-sha256", default=os.environ.get("RECOMMENDIQ_BUNDLE_SHA256")
    )
    args = parser.parse_args()
    if not run(args.bundle_sha256):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
