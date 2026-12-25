"""Reconcile frozen HTTP outcomes, latency histograms and admission counters."""

import json
import math
import os
from time import perf_counter

import httpx

from api.monitored import BOUNDS, PREFIX
from api.queued import MAX_PENDING, MAX_WAIT_SECONDS
from dashboard.client import DashboardSettings, RecommendIQClient
from scripts.load_container import describe, run_trial, sequential
from scripts.smoke_api import digest
from scripts.smoke_container import (
    API_URL,
    COMPOSE,
    docker_command,
    inspect_field,
    verify_compose,
)


def parse_metrics(document):
    """Strict parser of the fixed subset emitted by this service."""
    samples = {}
    for line in document.splitlines():
        if not line or line.startswith("#"):
            continue
        key, raw = line.rsplit(" ", 1)
        value = float(raw)
        if (
            not key.startswith(PREFIX)
            or key in samples
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("Invalid or duplicate monitoring sample.")
        samples[key] = value
    if not samples or not document.endswith("\n"):
        raise ValueError("Missing or truncated metrics document.")
    return samples


def metric(samples, name, labels=()):
    encoded = ",".join(f'{key}="{value}"' for key, value in labels)
    suffix = "{" + encoded + "}" if labels else ""
    return samples[PREFIX + name + suffix]


def delta(before, after, name, labels=()):
    result = metric(after, name, labels) - metric(before, name, labels)
    if result < 0:
        raise ValueError("Monitoring counter reset during the experiment.")
    return result


def histogram_valid(samples, name, labels=()):
    counts = [
        metric(samples, name + "_bucket", (*labels, ("le", str(bound))))
        for bound in BOUNDS
    ]
    counts.append(metric(samples, name + "_bucket", (*labels, ("le", "+Inf"))))
    return (
        counts == sorted(counts)
        and all(value.is_integer() for value in counts)
        and counts[-1] == metric(samples, name + "_count", labels)
    )


def interval_histogram(before, after, name, labels=()):
    """Summarize only new observations, using a conservative bucket bound."""
    count = delta(before, after, name + "_count", labels)
    total = delta(before, after, name + "_sum", labels)
    counts = [
        delta(before, after, name + "_bucket", (*labels, ("le", str(bound))))
        for bound in BOUNDS
    ]
    infinity = delta(before, after, name + "_bucket", (*labels, ("le", "+Inf")))
    if (
        not count.is_integer()
        or not all(value.is_integer() for value in counts)
        or counts != sorted(counts)
        or infinity != count
        or counts[-1] > infinity
    ):
        raise ValueError("Inconsistent histogram interval.")
    cutoff = None
    if count:
        cutoff = next(
            (
                bound * 1000
                for bound, cumulative in zip(BOUNDS, counts, strict=True)
                if cumulative >= 0.95 * count
            ),
            None,
        )
    return {
        "observations": int(count),
        "mean_ms": round(1000 * total / count, 4) if count else None,
        "p95_bucket_upper_bound_ms": cutoff,
        "p95_exceeds_largest_finite_bucket": bool(count and cutoff is None),
    }


def scrape(client):
    response = client.get("/metrics")
    response.raise_for_status()
    content_type = response.headers.get("content-type", "")
    if not content_type.startswith("text/plain") or "version=0.0.4" not in content_type:
        raise ValueError("Unexpected metrics content type.")
    return parse_metrics(response.text)


def verify_deployment(queue_report):
    platform = verify_compose()
    previous = queue_report["container_platform"]
    if (
        platform["api_os"] != previous["api_os"]
        or platform["api_architecture"] != previous["api_architecture"]
        or platform["images"]["dashboard"] != previous["images"]["dashboard"]
        or platform["images"]["api"] == previous["images"]["api"]
    ):
        raise ValueError(
            "Expected a new monitored API with unchanged platform/dashboard."
        )
    api = docker_command("compose", "-f", str(COMPOSE), "ps", "-q", "api")
    if inspect_field(api, ".Config.Cmd") != [
        "python",
        "-m",
        "uvicorn",
        "api.monitored:app",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--workers",
        "1",
        "--no-access-log",
    ]:
        raise ValueError("Expected the single-worker monitored entry point.")
    return platform


def reconcile(before, after, successes, busy, invalid, readiness):
    def labels(status):
        return (("route", "recommendations"), ("status", status))

    outcomes = {
        "http_successes": delta(before, after, "http_requests_total", labels("200")),
        "http_busy": delta(before, after, "http_requests_total", labels("503")),
        "http_invalid": delta(before, after, "http_requests_total", labels("422")),
        "http_internal_errors": delta(
            before, after, "http_requests_total", labels("500")
        ),
        "inference_started": delta(before, after, "inference_started_total"),
        "inference_completed": delta(before, after, "inference_completed_total"),
        "queue_full": delta(
            before, after, "queue_rejections_total", (("reason", "full"),)
        ),
        "queue_timeout": delta(
            before, after, "queue_rejections_total", (("reason", "timeout"),)
        ),
        "queue_cancelled_wait": delta(before, after, "queue_cancelled_wait_total"),
        "queue_wait_observations": delta(before, after, "queue_wait_seconds_count"),
        "worker_ok_observations": delta(
            before, after, "worker_duration_seconds_count", (("outcome", "ok"),)
        ),
        "worker_error_observations": delta(
            before, after, "worker_duration_seconds_count", (("outcome", "error"),)
        ),
        "worker_cancelled_observations": delta(
            before, after, "worker_duration_seconds_count", (("outcome", "cancelled"),)
        ),
        "readiness_successes": delta(
            before,
            after,
            "http_requests_total",
            (("route", "readiness"), ("status", "200")),
        ),
        "readiness_failures": delta(
            before,
            after,
            "http_requests_total",
            (("route", "readiness"), ("status", "503")),
        ),
    }
    check = {
        "http_counts_match": (
            outcomes["http_successes"] == successes
            and outcomes["http_busy"] == busy
            and outcomes["http_invalid"] == invalid
            and outcomes["http_internal_errors"] == 0
        ),
        "worker_and_queue_counts_match": (
            outcomes["inference_started"]
            == outcomes["inference_completed"]
            == outcomes["queue_wait_observations"]
            == outcomes["worker_ok_observations"]
            == successes
            and outcomes["queue_full"] + outcomes["queue_timeout"] == busy
            and outcomes["worker_error_observations"]
            == outcomes["worker_cancelled_observations"]
            == outcomes["queue_cancelled_wait"]
            == 0
        ),
        "readiness_count_includes_probes": (
            outcomes["readiness_successes"] >= readiness
            and outcomes["readiness_failures"] == 0
        ),
        "queue_drained": metric(after, "queue_pending")
        == metric(after, "inference_active")
        == 0,
        "queue_limits_retained": (
            metric(after, "queue_capacity")
            == metric(after, "queue_peak_pending")
            == MAX_PENDING
            and metric(after, "queue_wait_limit_seconds") == MAX_WAIT_SECONDS
            and metric(after, "inference_capacity") == 1
        ),
        "histograms_valid": all(
            histogram_valid(after, name, group)
            for name, group in [
                ("http_request_duration_seconds", labels("200")),
                ("http_request_duration_seconds", labels("503")),
                ("http_request_duration_seconds", labels("422")),
                ("queue_wait_seconds", ()),
                *[
                    ("worker_duration_seconds", (("outcome", outcome),))
                    for outcome in ("ok", "error", "cancelled")
                ],
            ]
        )
        and all(
            delta(before, after, "http_request_duration_seconds_count", labels(status))
            == expected
            for status, expected in (
                ("200", successes),
                ("503", busy),
                ("422", invalid),
            )
        ),
        "monotonic_uptime": metric(after, "uptime_seconds")
        >= metric(before, "uptime_seconds"),
    }
    return outcomes, check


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
    output = reports / "monitoring_smoke.json"
    if output.exists():
        raise FileExistsError("Monitoring smoke evidence already exists.")
    queue_path = reports / "container_queue_benchmark.json"
    baseline_path = reports / "container_load_benchmark.json"
    smoke_path = reports / "container_smoke.json"
    api_path = reports / "api_smoke.json"
    portable_path = reports / "portable_inference_smoke.json"
    reference_path = reports / "final_catalog_validation_smoke.json"
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    api = json.loads(api_path.read_text(encoding="utf-8"))
    portable = json.loads(portable_path.read_text(encoding="utf-8"))
    if (
        any(
            report["status"] != "passed"
            for report in (queue, baseline, smoke, api, portable)
        )
        or queue["bundle_manifest_sha256"] != settings.bundle_sha256
        or not all(queue["acceptance"].values())
        or digest(baseline_path) != queue["baseline_sha256"]
        or digest(smoke_path) != queue["container_smoke_sha256"]
        or digest(api_path) != smoke["prior_api_smoke_sha256"]
        or digest(portable_path) != api["portable_smoke_sha256"]
        or digest(reference_path)
        != portable["provenance"]["validation_smoke_report_sha256"]
        or portable["provenance"]["bundle_manifest_sha256"] != settings.bundle_sha256
    ):
        raise ValueError("Selected Phase 9C evidence chain is invalid.")
    platform = verify_deployment(queue)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    cases = smoke_reference_queries(
        resolve_path(reference["artifact_directory"]), reference["artifact_shards"]
    )
    if len(cases) != 16:
        raise ValueError("Expected the 16 frozen reference users.")
    with RecommendIQClient(settings) as verify:
        model = verify.verify_model()
    headers = {"X-API-Key": settings.api_key} if settings.api_key else {}
    phases = {}
    with httpx.Client(
        base_url=API_URL,
        headers=headers,
        trust_env=False,
        follow_redirects=False,
        timeout=httpx.Timeout(30.0, connect=3.0),
        limits=httpx.Limits(max_connections=17, max_keepalive_connections=17),
    ) as client:
        before = scrape(client)
        for name, level in (
            ("sequential", 1),
            ("within_capacity", 8),
            ("overload", 16),
            ("recovery", 1),
        ):
            started = perf_counter()
            if level == 1:
                outcomes = sequential(client, model, cases)
                probes = []
                duration = perf_counter() - started
            else:
                outcomes, probes, duration = run_trial(client, model, cases, level)
            phases[name] = describe(outcomes, probes, duration)
            print(
                f"{name}: {phases[name]['successes']}/16 accepted, "
                f"{phases[name]['busy_503']} busy, "
                f"{phases[name]['unexpected_failures']} unexpected",
                flush=True,
            )
        invalid = client.post("/v1/recommendations", json={"user_id": 0, "top_k": 10})
        after = scrape(client)
    successes = sum(row["successes"] for row in phases.values())
    busy = sum(row["busy_503"] for row in phases.values())
    readiness = sum(row["health_probes"] for row in phases.values())
    counters, checks = reconcile(before, after, successes, busy, 1, readiness)
    checks["invalid_request_rejected"] = invalid.status_code == 422
    checks["frozen_http_parity_and_recovery"] = (
        all(
            row["unexpected_failures"] == row["health_failures"] == 0
            for row in phases.values()
        )
        and all(
            phases[name]["successes"] == 16
            for name in ("sequential", "within_capacity", "recovery")
        )
        and phases["overload"]["successes"] > 0
        and phases["overload"]["busy_503"] > 0
    )
    # A fixed label vocabulary bounds the number of exported samples.
    checks["metrics_cardinality_bounded"] = len(after) <= 1200
    latency_intervals = {
        "http_success": interval_histogram(
            before,
            after,
            "http_request_duration_seconds",
            (("route", "recommendations"), ("status", "200")),
        ),
        "http_busy": interval_histogram(
            before,
            after,
            "http_request_duration_seconds",
            (("route", "recommendations"), ("status", "503")),
        ),
        "admitted_queue_wait": interval_histogram(before, after, "queue_wait_seconds"),
        "worker_success": interval_histogram(
            before, after, "worker_duration_seconds", (("outcome", "ok"),)
        ),
    }
    passed = all(checks.values())
    report = {
        "status": "passed" if passed else "failed",
        "task": "local_monitored_fifo_serving_smoke",
        "bundle_manifest_sha256": settings.bundle_sha256,
        "queue_benchmark_sha256": digest(queue_path),
        "container_platform": platform,
        "reference_users": 16,
        "recommendation_attempts": 64,
        "phases": phases,
        "counter_deltas": counters,
        "interval_latency_metrics": latency_intervals,
        "metric_sample_count": len(after),
        "acceptance": checks,
        "qualification": (
            "Process-local cumulative metrics; HTTP duration to final ASGI response "
            "dispatch; worker duration from admission to future completion; "
            "no assertion about production SLO or remote latency. "
            "No Prometheus server or alert delivery is tested here."
        ),
    }
    write_report(report, output)
    print(
        json.dumps(
            {
                "status": report["status"],
                "counter_deltas": counters,
                "metric_sample_count": len(after),
                "interval_latency_metrics": latency_intervals,
                "acceptance": checks,
                "report": str(output),
            },
            indent=2,
            allow_nan=False,
        )
    )
    return passed


if __name__ == "__main__":
    if not run():
        raise SystemExit(1)
