"""Compare bounded FIFO admission with the preserved Phase 9B benchmark."""

import json
import os
import random
from time import perf_counter

import httpx

from api.queued import MAX_PENDING, MAX_WAIT_SECONDS
from dashboard.client import DashboardSettings, RecommendIQClient
from scripts.load_container import (
    LEVELS,
    TOP_K,
    describe,
    run_trial,
    sequential,
    workload,
)
from scripts.smoke_api import digest
from scripts.smoke_container import (
    API_URL,
    COMPOSE,
    docker_command,
    inspect_field,
    verify_compose,
)

COUNTERS = ("started", "completed", "queue_full", "queue_timeout", "cancelled_wait")


def validate_baseline(baseline, smoke, pin, smoke_digest):
    if (
        baseline.get("status") != "passed"
        or smoke.get("status") != "passed"
        or baseline["bundle_manifest_sha256"] != pin
        or smoke["bundle_manifest_sha256"] != pin
        or baseline["container_smoke_sha256"] != smoke_digest
        or baseline["container_platform"] != smoke["container_platform"]
        or baseline["requests_per_trial"] != 64
        or baseline["repetitions"] != 3
        or baseline["reference_users"] != 16
        or baseline["top_k"] != TOP_K
        or baseline["seed"] != 42
        or baseline["total_measured_attempts"] != 960
        or [row["concurrency"] for row in baseline["aggregates"]] != list(LEVELS)
        or any(
            row["attempts"] != 192
            or row["unexpected_failures"] != 0
            or row["health_failures"] != 0
            for row in baseline["aggregates"]
        )
    ):
        raise ValueError(
            "Expected the successful, unchanged default Phase 9B baseline."
        )


def verify_queue_deployment(baseline):
    platform = verify_compose()
    old = baseline["container_platform"]
    if (
        platform["api_os"] != old["api_os"]
        or platform["api_architecture"] != old["api_architecture"]
        or platform["images"]["dashboard"] != old["images"]["dashboard"]
        or platform["images"]["api"] == old["images"]["api"]
    ):
        raise ValueError(
            "Expected a new API image and unchanged dashboard image/platform."
        )
    api = docker_command("compose", "-f", str(COMPOSE), "ps", "-q", "api")
    command = inspect_field(api, ".Config.Cmd")
    if command != [
        "python",
        "-m",
        "uvicorn",
        "api.queued:app",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--workers",
        "1",
        "--no-access-log",
    ]:
        raise ValueError("Expected the single-worker Phase 9C queue entry point.")
    return platform


def read_admission(client):
    response = client.get("/v1/admission")
    response.raise_for_status()
    state = response.json()
    if (
        state["mode"] != "bounded_fifo"
        or state["maximum_concurrent_inferences"] != 1
        or state["maximum_pending"] != MAX_PENDING
        or state["maximum_queue_wait_seconds"] != MAX_WAIT_SECONDS
        or state["active"] != 0
        or state["pending"] != 0
        or state["peak_pending"] > MAX_PENDING
        or state["started"] != state["completed"]
        or any(type(state[key]) is not int or state[key] < 0 for key in COUNTERS)
    ):
        raise ValueError("Unexpected queue configuration or non-idle runtime.")
    return state


def compare_aggregates(baseline, candidate):
    results = []
    for old, new in zip(baseline, candidate, strict=True):
        if old["concurrency"] != new["concurrency"]:
            raise ValueError("Benchmark concurrency levels differ.")
        results.append(
            {
                "concurrency": old["concurrency"],
                "baseline_success_rate": old["success_rate"],
                "queued_success_rate": new["success_rate"],
                "success_rate_gain_percentage_points": round(
                    100 * (new["success_rate"] - old["success_rate"]), 4
                ),
                "baseline_busy": old["busy_503"],
                "queued_busy": new["busy_503"],
                "baseline_accepted_per_second": old["accepted_requests_per_second"],
                "queued_accepted_per_second": new["accepted_requests_per_second"],
                "baseline_success_p95_ms": old["successful_http_latency_ms"]["p95"],
                "queued_success_p95_ms": (
                    new["successful_http_latency_ms"]["p95"]
                    if new["successful_http_latency_ms"]
                    else None
                ),
            }
        )
    return results


def counter_delta(before, after):
    difference = {key: after[key] - before[key] for key in COUNTERS}
    if any(value < 0 for value in difference.values()):
        raise ValueError("Admission counters reset during the benchmark.")
    return difference


def acceptance(aggregates, warmup, recovery, counts, peak_pending):
    successes = sum(row["successes"] for row in aggregates)
    busy = sum(row["busy_503"] for row in aggregates)
    return {
        "all_measured_responses_and_health_valid": all(
            row["unexpected_failures"] == 0
            and row["health_failures"] == 0
            and row["successes"] > 0
            for row in aggregates
        ),
        "all_requests_accepted_through_concurrency_8": all(
            row["success_rate"] == 1.0 for row in aggregates if row["concurrency"] <= 8
        ),
        "backpressure_exercised_at_16": aggregates[-1]["busy_503"] > 0,
        "warmup_and_recovery": warmup["successes"] == recovery["successes"] == 16,
        "queue_capacity_respected_and_exercised": peak_pending == MAX_PENDING,
        "server_counters_reconcile": (
            counts["started"] == counts["completed"] == successes + 32
            and counts["queue_full"] + counts["queue_timeout"] == busy
            and counts["cancelled_wait"] == 0
        ),
    }


def run():
    from src.models.dataset import load_model_config
    from src.models.inference import smoke_reference_queries
    from src.models.prepare import write_report
    from src.utils.config import resolve_path

    settings = DashboardSettings(
        API_URL,
        os.environ.get("RECOMMENDIQ_BUNDLE_SHA256", ""),
        os.environ.get("RECOMMENDIQ_API_KEY") or None,
    )
    reports = resolve_path(load_model_config()["reports"]["directory"])
    path = reports / "container_queue_benchmark.json"
    if path.exists():
        raise FileExistsError("Queue benchmark already exists; preserve the evidence.")
    baseline_path = reports / "container_load_benchmark.json"
    smoke_path = reports / "container_smoke.json"
    api_path = reports / "api_smoke.json"
    portable_path = reports / "portable_inference_smoke.json"
    reference_path = reports / "final_catalog_validation_smoke.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    api = json.loads(api_path.read_text(encoding="utf-8"))
    portable = json.loads(portable_path.read_text(encoding="utf-8"))
    validate_baseline(baseline, smoke, settings.bundle_sha256, digest(smoke_path))
    if (
        api["status"] != "passed"
        or portable["status"] != "passed"
        or api["bundle_manifest_sha256"] != settings.bundle_sha256
        or portable["provenance"]["bundle_manifest_sha256"] != settings.bundle_sha256
        or digest(api_path) != smoke["prior_api_smoke_sha256"]
        or digest(portable_path) != api["portable_smoke_sha256"]
        or digest(reference_path)
        != portable["provenance"]["validation_smoke_report_sha256"]
    ):
        raise ValueError("Frozen serving evidence chain differs.")
    platform = verify_queue_deployment(baseline)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    cases = smoke_reference_queries(
        resolve_path(reference["artifact_directory"]), reference["artifact_shards"]
    )
    if len(cases) != 16:
        raise ValueError("Expected the frozen reference cohort.")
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
        before = read_admission(client)
        if before["peak_pending"] != 0 or any(before[key] for key in COUNTERS):
            raise ValueError("Start a fresh Phase 9C API before benchmarking.")
        started = perf_counter()
        warmup = describe(
            sequential(client, model, cases), [], perf_counter() - started
        )
        if warmup["successes"] != 16:
            raise RuntimeError("Queue warm-up failed; no concurrent test attempted.")
        for repetition in range(1, 4):
            order = list(LEVELS)
            random.Random(42 + repetition).shuffle(order)
            for level in order:
                selected = workload(cases, 64, 4200 + repetition)
                outcomes, health, duration = run_trial(client, model, selected, level)
                summary = describe(outcomes, health, duration)
                trials.append(
                    {"repetition": repetition, "concurrency": level, **summary}
                )
                all_results, all_health, durations = grouped[level]
                all_results.extend(outcomes)
                all_health.extend(health)
                durations.append(duration)
                print(
                    f"Round {repetition} | concurrency={level:2d} | "
                    f"200={summary['successes']:3d} | busy={summary['busy_503']:3d} | "
                    f"accepted/s={summary['accepted_requests_per_second']:.2f}",
                    flush=True,
                )
        started = perf_counter()
        recovery = describe(
            sequential(client, model, cases), [], perf_counter() - started
        )
        after = read_admission(client)

    aggregates = [
        {"concurrency": level, **describe(results, health, sum(durations))}
        for level, (results, health, durations) in grouped.items()
    ]
    counts = counter_delta(before, after)
    checks = acceptance(aggregates, warmup, recovery, counts, after["peak_pending"])
    passed = all(checks.values())
    report = {
        "status": "passed" if passed else "failed",
        "task": "local_bounded_fifo_vs_immediate_rejection",
        "baseline_sha256": digest(baseline_path),
        "container_smoke_sha256": digest(smoke_path),
        "bundle_manifest_sha256": settings.bundle_sha256,
        "container_platform": platform,
        "maximum_pending": MAX_PENDING,
        "maximum_queue_wait_seconds": MAX_WAIT_SECONDS,
        "maximum_concurrent_inferences": 1,
        "reference_users": 16,
        "top_k": TOP_K,
        "requests_per_trial": 64,
        "repetitions": 3,
        "seed": 42,
        "total_measured_attempts": 960,
        "warmup": warmup,
        "trials": trials,
        "aggregates": aggregates,
        "post_load_recovery": recovery,
        "admission_before": before,
        "admission_after": after,
        "admission_counter_delta": counts,
        "comparison": compare_aggregates(baseline["aggregates"], aggregates),
        "acceptance": checks,
        "qualification": (
            "Separate local synchronized-wave runs, identical finite workloads, no retries. "
            "Queue deadline bounds waiting, not execution. Not sustained open-loop "
            "capacity, a remote latency benchmark, or a production SLA."
        ),
    }
    write_report(report, path)
    print(
        json.dumps(
            {
                "status": report["status"],
                "comparison": report["comparison"],
                "admission_counter_delta": counts,
                "admission_after": after,
                "acceptance": checks,
                "post_load_recovery": recovery,
                "report": str(path),
            },
            indent=2,
            allow_nan=False,
        )
    )
    return passed


if __name__ == "__main__":
    if not run():
        raise SystemExit(1)
