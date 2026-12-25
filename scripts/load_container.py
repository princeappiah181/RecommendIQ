"""Bounded, reproducible local HTTP concurrency benchmark for RecommendIQ."""

import argparse
import json
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Barrier
from time import perf_counter

import httpx

from dashboard.client import DashboardSettings, RecommendIQClient
from scripts.smoke_api import digest, latency_summary, verify_http_recommendations
from scripts.smoke_container import API_URL, verify_compose

LEVELS = (1, 2, 4, 8, 16)
TOP_K = 200
BUSY_DETAIL = "Recommendation engine is busy. Retry shortly."


@dataclass(frozen=True)
class Outcome:
    kind: str
    http_ms: float
    engine_ms: float | None = None
    status: int | None = None
    score_difference: float | None = None
    cold: bool | None = None


def correlate(response, payload):
    request_id = response.headers.get("X-Request-ID")
    return (
        bool(request_id)
        and payload.get("request_id", request_id) == request_id
        and response.headers.get("Cache-Control") == "no-store"
    )


def recommendation_request(client, case, model, gate=None):
    """Count expected overload separately from incorrect responses."""
    if gate is not None:
        gate.wait(timeout=10)
    user, expected = case
    started = perf_counter()
    try:
        response = client.post(
            "/v1/recommendations", json={"user_id": user, "top_k": TOP_K}
        )
        payload = response.json()
        elapsed = (perf_counter() - started) * 1000
    except httpx.HTTPError:
        return Outcome("transport_error", (perf_counter() - started) * 1000)
    except ValueError:
        return Outcome("invalid_json", (perf_counter() - started) * 1000)
    status = response.status_code
    if not isinstance(payload, dict) or not correlate(response, payload):
        return Outcome("contract_error", elapsed, status=status)
    if status == 503:
        if (
            response.headers.get("Retry-After") == "1"
            and payload.get("detail") == BUSY_DETAIL
            and payload.get("request_id") == response.headers.get("X-Request-ID")
        ):
            return Outcome("busy", elapsed, status=status)
        return Outcome("unexpected_503", elapsed, status=status)
    if status != 200:
        return Outcome("unexpected_status", elapsed, status=status)
    try:
        difference = verify_http_recommendations(payload, expected, user)
        if payload["bundle_version"] != model.bundle_version:
            raise ValueError("Serving model version changed.")
    except (ValueError, KeyError, TypeError):
        return Outcome("parity_error", elapsed, status=status)
    return Outcome(
        "success",
        elapsed,
        float(payload["inference_ms"]),
        status,
        difference,
        bool(payload["user_is_cold"]),
    )


def readiness_request(client, model, gate):
    gate.wait(timeout=10)
    started = perf_counter()
    try:
        response = client.get("/health/ready")
        payload = response.json()
        elapsed = (perf_counter() - started) * 1000
    except (httpx.HTTPError, ValueError):
        return Outcome("health_error", (perf_counter() - started) * 1000)
    if (
        response.status_code != 200
        or not isinstance(payload, dict)
        or not correlate(response, payload)
        or payload.get("status") != "ready"
        or payload.get("bundle_version") != model.bundle_version
    ):
        return Outcome("health_error", elapsed, status=response.status_code)
    return Outcome("healthy", elapsed, status=200)


def workload(cases, count, seed):
    """Uniform user coverage, deterministic random ordering."""
    if len(cases) != 16 or count < 16 or count % 16:
        raise ValueError("Request count must be a positive multiple of 16.")
    selected = list(cases) * (count // len(cases))
    random.Random(seed).shuffle(selected)
    return selected


def run_trial(client, model, cases, concurrency):
    """Synchronized waves, one readiness probe per wave, no retry or queue."""
    if concurrency not in LEVELS or len(cases) % concurrency:
        raise ValueError("Unsupported concurrency or incomplete wave.")
    requests, health = [], []
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency + 1) as executor:
        for offset in range(0, len(cases), concurrency):
            gate = Barrier(concurrency + 1)
            futures = [
                executor.submit(recommendation_request, client, case, model, gate)
                for case in cases[offset : offset + concurrency]
            ]
            probe = executor.submit(readiness_request, client, model, gate)
            requests.extend(future.result() for future in futures)
            health.append(probe.result())
    return requests, health, perf_counter() - started


def describe(results, health, duration):
    counts = Counter(item.kind for item in results)
    success = [item for item in results if item.kind == "success"]
    busy = [item for item in results if item.kind == "busy"]
    successful_health = [item for item in health if item.kind == "healthy"]

    def summarize(values):
        return latency_summary(values) if values else None

    return {
        "attempts": len(results),
        "successes": len(success),
        "busy_503": len(busy),
        "unexpected_failures": len(results) - len(success) - len(busy),
        "outcomes": dict(counts),
        "success_rate": len(success) / len(results),
        "elapsed_seconds": round(duration, 4),
        "attempts_per_second": round(len(results) / duration, 4),
        "accepted_requests_per_second": round(len(success) / duration, 4),
        "successful_http_latency_ms": summarize([item.http_ms for item in success]),
        "successful_engine_latency_ms": summarize([item.engine_ms for item in success]),
        "busy_http_latency_ms": summarize([item.http_ms for item in busy]),
        "warm_successes": sum(item.cold is False for item in success),
        "cold_successes": sum(item.cold is True for item in success),
        "maximum_final_score_absolute_difference": max(
            (item.score_difference for item in success), default=None
        ),
        "health_probes": len(health),
        "health_failures": len(health) - len(successful_health),
        "health_latency_ms": summarize([item.http_ms for item in successful_health]),
    }


def sequential(client, model, cases):
    return [recommendation_request(client, case, model) for case in cases]


def run(requests_per_trial=64, repetitions=3):
    from src.models.dataset import load_model_config
    from src.models.inference import smoke_reference_queries
    from src.models.prepare import write_report
    from src.utils.config import resolve_path

    if requests_per_trial not in (32, 64, 128, 256) or not 1 <= repetitions <= 5:
        raise ValueError("Use 32, 64, 128 or 256 attempts and 1 to 5 repetitions.")
    settings = DashboardSettings(
        API_URL,
        os.environ.get("RECOMMENDIQ_BUNDLE_SHA256", ""),
        os.environ.get("RECOMMENDIQ_API_KEY") or None,
    )
    reports = resolve_path(load_model_config()["reports"]["directory"])
    path = reports / "container_load_benchmark.json"
    if path.exists():
        raise FileExistsError(
            "Load benchmark already exists; preserve the existing evidence."
        )
    container_path = reports / "container_smoke.json"
    api_path = reports / "api_smoke.json"
    portable_path = reports / "portable_inference_smoke.json"
    reference_path = reports / "final_catalog_validation_smoke.json"
    evidence = json.loads(container_path.read_text(encoding="utf-8"))
    api = json.loads(api_path.read_text(encoding="utf-8"))
    portable = json.loads(portable_path.read_text(encoding="utf-8"))
    if (
        evidence["status"] != "passed"
        or api["status"] != "passed"
        or portable["status"] != "passed"
        or evidence["bundle_manifest_sha256"] != settings.bundle_sha256
        or api["bundle_manifest_sha256"] != settings.bundle_sha256
        or portable["provenance"]["bundle_manifest_sha256"] != settings.bundle_sha256
        or digest(api_path) != evidence["prior_api_smoke_sha256"]
        or digest(portable_path) != api["portable_smoke_sha256"]
        or digest(reference_path)
        != portable["provenance"]["validation_smoke_report_sha256"]
    ):
        raise ValueError("Frozen serving evidence chain differs.")
    platform = verify_compose()
    if platform != evidence["container_platform"]:
        raise ValueError(
            "Current images differ from the validated container smoke run."
        )
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    cases = smoke_reference_queries(
        resolve_path(reference["artifact_directory"]), reference["artifact_shards"]
    )
    if len(cases) != 16:
        raise ValueError("Expected the frozen 16-user reference cohort.")
    with RecommendIQClient(settings) as verify:
        model = verify.verify_model()

    headers = {"X-API-Key": settings.api_key} if settings.api_key else {}
    trials = []
    grouped = {level: ([], [], []) for level in LEVELS}
    with httpx.Client(
        base_url=API_URL,
        headers=headers,
        trust_env=False,
        follow_redirects=False,
        timeout=httpx.Timeout(30.0, connect=3.0),
        limits=httpx.Limits(max_connections=17, max_keepalive_connections=17),
    ) as client:
        started = perf_counter()
        warmup = sequential(client, model, cases)
        warmup_summary = describe(warmup, [], perf_counter() - started)
        if warmup_summary["successes"] != len(cases):
            raise RuntimeError(
                "Sequential warm-up failed; no concurrent test attempted."
            )
        print(
            f"Warm-up: {len(cases)} verified requests (excluded from measured trials)."
        )
        for repetition in range(1, repetitions + 1):
            order = list(LEVELS)
            random.Random(42 + repetition).shuffle(order)
            for level in order:
                selected = workload(cases, requests_per_trial, 4200 + repetition)
                outcomes, probes, duration = run_trial(client, model, selected, level)
                summary = describe(outcomes, probes, duration)
                trials.append(
                    {"repetition": repetition, "concurrency": level, **summary}
                )
                all_results, all_probes, durations = grouped[level]
                all_results.extend(outcomes)
                all_probes.extend(probes)
                durations.append(duration)
                print(
                    f"Round {repetition} | concurrency={level:2d} | "
                    f"200={summary['successes']:3d} | busy={summary['busy_503']:3d} | "
                    f"unexpected={summary['unexpected_failures']} | "
                    f"accepted/s={summary['accepted_requests_per_second']:.2f}",
                    flush=True,
                )
        started = perf_counter()
        recovery = sequential(client, model, cases)
        recovery_summary = describe(recovery, [], perf_counter() - started)

    aggregate = []
    for level, (outcomes, probes, durations) in grouped.items():
        summary = describe(outcomes, probes, sum(durations))
        aggregate.append({"concurrency": level, **summary})
    passed = (
        all(
            stage["unexpected_failures"] == 0
            and stage["health_failures"] == 0
            and stage["successes"] > 0
            for stage in trials
        )
        and aggregate[0]["busy_503"] == 0
        and any(stage["busy_503"] > 0 for stage in aggregate[1:])
        and recovery_summary["successes"] == len(cases)
    )
    report = {
        "status": "passed" if passed else "failed",
        "task": "local_container_synchronized_wave_concurrency_benchmark",
        "bundle_manifest_sha256": settings.bundle_sha256,
        "container_smoke_sha256": digest(container_path),
        "container_platform": platform,
        "reference_users": 16,
        "top_k": TOP_K,
        "requests_per_trial": requests_per_trial,
        "repetitions": repetitions,
        "total_measured_attempts": requests_per_trial * repetitions * len(LEVELS),
        "seed": 42,
        "warmup": warmup_summary,
        "trials": trials,
        "aggregates": aggregate,
        "post_load_recovery": recovery_summary,
        "qualification": (
            "Local synchronized waves with equal attempts across levels; one concurrent "
            "readiness probe per wave; no retries; warm-up and recovery excluded. "
            "Accepted and busy latencies are separate; not an open-loop production benchmark. "
            "Warm-up is not a controlled process cold-start experiment."
        ),
    }
    write_report(report, path)
    print(
        json.dumps(
            {
                "status": report["status"],
                "total_measured_attempts": report["total_measured_attempts"],
                "aggregates": aggregate,
                "post_load_recovery": recovery_summary,
                "report": str(path),
            },
            indent=2,
            allow_nan=False,
        )
    )
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--requests-per-trial", type=int, default=64, choices=(32, 64, 128, 256)
    )
    parser.add_argument("--repetitions", type=int, default=3, choices=range(1, 6))
    args = parser.parse_args()
    if not run(args.requests_per_trial, args.repetitions):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
