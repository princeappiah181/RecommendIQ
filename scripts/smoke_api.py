"""Check loopback HTTP inference against sealed, label-free Phase 7A scores."""

import argparse
import hashlib
import json
import math
import os
from time import perf_counter
from urllib.parse import urlsplit

import httpx
import numpy as np

from api.schemas import (
    CANDIDATE_BUDGET,
    FEATURE_COUNT,
    RANKING_POLICY,
    RETRIEVAL_POLICY,
    ModelInfo,
    RecommendationResponse,
)


def loopback_url(value):
    """Do not send credentials or smoke queries to an external server."""
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise ValueError("Use a loopback HTTP(S) base URL with no path or credentials.")
    return value.rstrip("/")


def checked_response(response):
    """Do not print server bodies on failed requests."""
    response.raise_for_status()
    if not response.headers.get("X-Request-ID"):
        raise ValueError("Missing response correlation ID.")
    if response.headers.get("Cache-Control") != "no-store":
        raise ValueError("Missing response cache protection.")
    payload = response.json()
    if (
        "request_id" in payload
        and payload["request_id"] != response.headers["X-Request-ID"]
    ):
        raise ValueError("Response correlation ID differs from header.")
    return payload


def verify_http_recommendations(payload, expected, user_id):
    """Compare the complete API ranking with the existing candidate oracle."""
    result = RecommendationResponse.model_validate(payload)
    items = result.recommendations
    if (
        result.user_id != user_id
        or result.requested_top_k != CANDIDATE_BUDGET
        or result.candidate_count != len(items)
        or result.returned_count != CANDIDATE_BUDGET
        or len(items) != len(expected["movieId"])
        or not np.all(expected["userId"] == user_id)
        or not np.all(expected["timestamp"] == result.query_timestamp)
        or not np.all(expected["user_is_cold"] == int(result.user_is_cold))
        or result.retrieval_policy != RETRIEVAL_POLICY
        or result.ranking_policy != RANKING_POLICY
        or (result.user_is_cold and result.retrieval_personalized)
    ):
        raise ValueError("HTTP query metadata differs from sealed reference.")
    allowed = {"movie_id", "title", "genres", "rank", "retrieval_rank", "score"}
    if any(set(item) != allowed for item in payload["recommendations"]):
        raise ValueError("Unexpected recommendation response field.")
    if {"training_seen_movies", "ranker_score"} & payload.keys():
        raise ValueError("Unexpected private inference fields.")
    for attr, column in (
        ("movie_id", "movieId"),
        ("retrieval_rank", "retrieval_rank"),
        ("rank", "recommendation_rank"),
    ):
        if not np.array_equal(
            [getattr(item, attr) for item in items], expected[column]
        ):
            raise ValueError(f"HTTP parity ordering differs: {column}")
    final = np.asarray([item.score for item in items])
    if not np.allclose(final, expected["final_score"], rtol=0, atol=1e-12):
        raise ValueError("HTTP final ranking scores differ.")
    return float(np.max(np.abs(final - expected["final_score"])))


def latency_summary(values):
    return {
        "minimum": round(float(np.min(values)), 4),
        "median": round(float(np.median(values)), 4),
        "p95": round(float(np.percentile(values, 95)), 4),
        "maximum": round(float(np.max(values)), 4),
        "observations": len(values),
    }


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run(base_url):
    """Measure a running local API, never refit or read evaluation interactions."""
    from src.models.dataset import load_model_config
    from src.models.inference import smoke_reference_queries
    from src.models.prepare import write_report
    from src.utils.config import resolve_path

    started = perf_counter()
    base_url = loopback_url(base_url)
    reports = resolve_path(load_model_config()["reports"]["directory"])
    report_path = reports / "api_smoke.json"
    if report_path.exists():
        raise FileExistsError("API smoke report already exists; preserve it.")
    portable_path = reports / "portable_inference_smoke.json"
    prior_path = reports / "final_catalog_validation_smoke.json"
    portable = json.loads(portable_path.read_text(encoding="utf-8"))
    provenance = portable["provenance"]
    if (
        portable["status"] != "passed"
        or portable["candidate_key_mismatches"] != 0
        or portable["recommendation_rank_mismatches"] != 0
        or portable["task"] != "portable_frozen_recommendation_inference"
        or digest(prior_path) != provenance["validation_smoke_report_sha256"]
    ):
        raise ValueError("Portable or sealed validation smoke reference differs.")
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    cases = smoke_reference_queries(
        resolve_path(prior["artifact_directory"]), prior["artifact_shards"]
    )
    if len(cases) != 16:
        raise ValueError("Expected eight warm and eight cold queries.")
    headers = {}
    if key := os.environ.get("RECOMMENDIQ_API_KEY"):
        headers["X-API-Key"] = key
    timings, inference = [], []
    difference = 0.0
    rows = 0
    first_items = None
    with httpx.Client(
        base_url=base_url, timeout=30, trust_env=False, headers=headers
    ) as client:
        live = checked_response(client.get("/health/live"))
        ready = checked_response(client.get("/health/ready"))
        info = ModelInfo.model_validate(checked_response(client.get("/v1/model")))
        if (
            live["status"] != "alive"
            or ready["status"] != "ready"
            or ready["bundle_version"] != info.bundle_version
            or info.bundle_manifest_sha256 != provenance["bundle_manifest_sha256"]
            or info.bundle_version != provenance["bundle_version"]
            or info.training_rows != provenance["training_rows"]
            or info.training_catalog_movies != provenance["training_catalog_movies"]
            or info.query_timestamp != provenance["train_max_timestamp"] + 1
            or info.predictor_count != FEATURE_COUNT
            or info.candidate_budget != CANDIDATE_BUDGET
            or info.retrieval_policy != RETRIEVAL_POLICY
            or info.ranking_policy != RANKING_POLICY
            or info.retrieval_weight != 0.75
            or info.ranker_weight != 0.25
        ):
            raise ValueError("Serving model metadata does not match the frozen bundle.")
        for user, expected in cases:
            request_started = perf_counter()
            payload = checked_response(
                client.post(
                    "/v1/recommendations",
                    json={"user_id": user, "top_k": CANDIDATE_BUDGET},
                )
            )
            elapsed = (perf_counter() - request_started) * 1000
            difference = max(
                difference, verify_http_recommendations(payload, expected, user)
            )
            if payload["bundle_version"] != info.bundle_version:
                raise ValueError("Response bundle version differs.")
            timings.append(elapsed)
            inference.append(float(payload["inference_ms"]))
            rows += payload["returned_count"]
            if first_items is None:
                first_items = payload["recommendations"]
            cohort = "cold" if payload["user_is_cold"] else "warm"
            print(f"User {user}: {cohort}; {elapsed:.2f} ms HTTP; parity passed")
        if rows != 3200:
            raise ValueError("Reference candidate count differs.")
        short = checked_response(
            client.post(
                "/v1/recommendations", json={"user_id": cases[0][0], "top_k": 10}
            )
        )
        if (
            short["recommendations"] != first_items[:10]
            or short["returned_count"] != 10
        ):
            raise ValueError("Repeated query or top-K prefix parity failed.")
        unseen = int(provenance["max_training_user_id"]) + 1
        cold = RecommendationResponse.model_validate(
            checked_response(
                client.post(
                    "/v1/recommendations", json={"user_id": unseen, "top_k": 10}
                )
            )
        )
        if (
            cold.user_id != unseen
            or not cold.user_is_cold
            or cold.retrieval_personalized
            or cold.returned_count != 10
            or cold.candidate_count != CANDIDATE_BUDGET
        ):
            raise ValueError("Training-unseen user fallback failed.")
        invalid = client.post("/v1/recommendations", json={"user_id": 0, "top_k": 10})
        if invalid.status_code != 422 or invalid.json().get(
            "request_id"
        ) != invalid.headers.get("X-Request-ID"):
            raise ValueError("HTTP request validation failed.")
    if not all(math.isfinite(x) and x >= 0 for x in inference):
        raise ValueError("Invalid inference latency.")
    report = {
        "status": "passed",
        "task": "frozen_recommendation_http_smoke",
        "bundle_manifest_sha256": info.bundle_manifest_sha256,
        "portable_smoke_sha256": digest(portable_path),
        "reference_queries": len(cases),
        "warm_reference_queries": 8,
        "cold_reference_queries": 8,
        "reference_candidate_rows": rows,
        "candidate_key_mismatches": 0,
        "recommendation_rank_mismatches": 0,
        "maximum_final_score_absolute_difference": difference,
        "top_k_prefix_parity": True,
        "unseen_user_fallback_passed": True,
        "invalid_request_rejected": True,
        "http_latency_ms": latency_summary(timings),
        "engine_latency_ms": latency_summary(inference),
        "portable_baseline_latency_ms": portable["latency_ms"],
        "latency_qualification": (
            "16 sequential loopback requests, full JSON responses with 200 candidates; "
            "excludes startup; separate runs; not concurrent load or remote latency."
        ),
        "reference_source": "sealed label-free validation candidate scores",
        "elapsed_seconds": round(perf_counter() - started, 4),
    }
    write_report(report, report_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    print(json.dumps(run(args.base_url), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
