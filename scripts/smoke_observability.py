"""Verify collection and provisioned dashboard against live frozen outcomes."""

import json
import math
import os
from pathlib import Path
from time import monotonic, perf_counter, sleep

import httpx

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
from scripts.smoke_monitoring import metric, reconcile, scrape

ROOT = Path(__file__).resolve().parents[1]
PROM_URL = "http://127.0.0.1:19090"
GRAFANA_URL = "http://127.0.0.1:13000"
DS_UID = "recommendiq-prometheus"
DASH_UID = "recommendiq-serving"
DASH_PATH = ROOT / "deploy/observability/grafana/dashboards/serving.json"
RULE_NAMES = {
    "RecommendIQTargetUnavailable",
    "RecommendIQInternalErrors",
    "RecommendIQQueueTimeout",
    "RecommendIQElevatedBusyFraction",
}
# Direct API metric name and labels; matching single-series aggregate in Prometheus.
COUNTERS = {
    "http_successes": (
        "http_requests_total",
        (("route", "recommendations"), ("status", "200")),
    ),
    "http_busy": (
        "http_requests_total",
        (("route", "recommendations"), ("status", "503")),
    ),
    "http_invalid": (
        "http_requests_total",
        (("route", "recommendations"), ("status", "422")),
    ),
    "http_internal_errors": (
        "http_requests_total",
        (("route", "recommendations"), ("status", "500")),
    ),
    "inference_started": ("inference_started_total", ()),
    "inference_completed": ("inference_completed_total", ()),
    "queue_full": ("queue_rejections_total", (("reason", "full"),)),
    "queue_timeout": ("queue_rejections_total", (("reason", "timeout"),)),
    "queue_wait_observations": ("queue_wait_seconds_count", ()),
    "worker_ok_observations": ("worker_duration_seconds_count", (("outcome", "ok"),)),
    "queue_pending": ("queue_pending", ()),
    "inference_active": ("inference_active", ()),
}


def single_value(document):
    if document.get("status") != "success":
        raise ValueError("Monitoring query did not succeed.")
    data = document["data"]
    if data["resultType"] != "vector" or len(data["result"]) != 1:
        raise ValueError("Expected one instant-vector sample.")
    timestamp, raw = data["result"][0]["value"]
    value = float(raw)
    if not math.isfinite(value) or not math.isfinite(float(timestamp)):
        raise ValueError("Monitoring query returned a non-finite value.")
    return value


def query(client, expression, prefix=""):
    response = client.get(prefix + "/api/v1/query", params={"query": expression})
    response.raise_for_status()
    return single_value(response.json())


def collect_direct(samples):
    return {
        key: metric(samples, name, labels) for key, (name, labels) in COUNTERS.items()
    }


def collect_prometheus(client, prefix=""):
    results = {}
    for key, (name, labels) in COUNTERS.items():
        selection = ",".join(
            f'{label}="{value}"' for label, value in (("job", "recommendiq"), *labels)
        )
        expression = "sum(recommendiq_" + name + "{" + selection + "})"
        results[key] = query(client, expression, prefix)
    return results


def wait_matching(client, expected, timeout=60):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        try:
            if query(client, 'up{job="recommendiq"}') == 1:
                found = collect_prometheus(client)
                if found == expected:
                    return found
        except (httpx.HTTPError, ValueError, KeyError):
            sleep(1)
            continue
        sleep(1)
    raise RuntimeError(
        "Prometheus did not collect the expected API counters before timeout."
    )


def target_ready(document):
    targets = document["data"]["activeTargets"]
    selected = [item for item in targets if item["labels"].get("job") == "recommendiq"]
    return (
        document.get("status") == "success"
        and len(selected) == 1
        and selected[0]["health"] == "up"
        and selected[0]["scrapeUrl"] == "http://api:8000/metrics"
        and not selected[0]["lastError"]
    )


def alert_inventory(document):
    if document.get("status") != "success":
        raise ValueError("Prometheus rules query failed.")
    selected = [
        rule
        for group in document["data"]["groups"]
        if group["name"] == "recommendiq-serving"
        for rule in group["rules"]
    ]
    if (
        len(selected) != len(RULE_NAMES)
        or {rule["name"] for rule in selected} != RULE_NAMES
        or any(
            rule["type"] != "alerting" or rule["health"] != "ok" for rule in selected
        )
    ):
        raise ValueError("Alert rules are missing or not evaluating successfully.")
    return {rule["name"]: rule["state"] for rule in selected}


def dashboard_signature(document):
    return {
        panel["id"]: (panel["title"], [target["expr"] for target in panel["targets"]])
        for panel in document["panels"]
    }


def verify_dashboard(payload, expected):
    dashboard = payload["dashboard"]
    if (
        dashboard["uid"] != DASH_UID
        or dashboard["title"] != expected["title"]
        or dashboard_signature(dashboard) != dashboard_signature(expected)
        or not payload["meta"].get("provisioned")
    ):
        raise ValueError(
            "Provisioned Grafana dashboard differs from repository definition."
        )
    return len(dashboard["panels"])


def verify_observer(container, expected_tag, host_port, internal_port, expected_mounts):
    if (
        inspect_field(container, ".Config.Image") != expected_tag
        or inspect_field(container, ".Config.User").split(":")[0] in ("", "0", "root")
        or not inspect_field(container, ".HostConfig.ReadonlyRootfs")
        or "ALL" not in inspect_field(container, ".HostConfig.CapDrop")
        or not any(
            "no-new-privileges" in item
            for item in inspect_field(container, ".HostConfig.SecurityOpt")
        )
        or {
            key: values
            for key, values in inspect_field(
                container, ".NetworkSettings.Ports"
            ).items()
            if values
        }
        != {
            f"{internal_port}/tcp": [
                {"HostIp": "127.0.0.1", "HostPort": str(host_port)}
            ]
        }
    ):
        raise ValueError("Monitoring container isolation or pinned image differs.")
    mounts = {
        entry["Destination"]: (entry["Type"], entry["RW"])
        for entry in inspect_field(container, ".Mounts")
        if entry["Type"] in {"bind", "volume"}
        and not entry["Destination"].startswith("/run/secrets/")
    }
    if mounts != expected_mounts:
        raise ValueError("Unexpected observer configuration or data mounts.")
    # No observer should be able to access the model bundle.
    return inspect_field(container, ".Image")


def verify_deployment(previous):
    current = verify_compose()
    if current != previous:
        raise ValueError("Existing monitored API or dashboard image changed.")
    args = (
        "compose",
        "-f",
        str(COMPOSE),
        "-f",
        str(ROOT / "compose.monitoring.yaml"),
        "-f",
        str(ROOT / "compose.observability.yaml"),
    )
    api = docker_command(*args, "ps", "-q", "api")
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
        raise ValueError("Monitored API command differs.")
    prom = docker_command(*args, "ps", "-q", "prometheus")
    grafana = docker_command(*args, "ps", "-q", "grafana")
    if not prom or not grafana or "\n" in prom or "\n" in grafana:
        raise ValueError("Expected one running container for each observer.")
    prom_image = verify_observer(
        prom,
        "prom/prometheus:v3.13.7",
        19090,
        9090,
        {"/etc/prometheus": ("bind", False), "/prometheus": ("volume", True)},
    )
    grafana_image = verify_observer(
        grafana,
        "grafana/grafana:13.4.1-ubuntu",
        13000,
        3000,
        {
            "/etc/grafana/provisioning": ("bind", False),
            "/etc/grafana/dashboards": ("bind", False),
            "/var/lib/grafana": ("volume", True),
        },
    )
    return {
        "existing_services": current,
        "prometheus_image": prom_image,
        "grafana_image": grafana_image,
    }


def verify_grafana(client, expected):
    health = client.get("/api/health")
    health.raise_for_status()
    if health.json()["database"] != "ok":
        raise ValueError("Grafana database not ready.")
    source = client.get(f"/api/datasources/uid/{DS_UID}")
    source.raise_for_status()
    source_data = source.json()
    if (
        source_data["uid"] != DS_UID
        or source_data["type"] != "prometheus"
        or source_data["url"] != "http://prometheus:9090"
        or source_data["access"] != "proxy"
    ):
        raise ValueError("Grafana data source is misconfigured.")
    dashboard = client.get(f"/api/dashboards/uid/{DASH_UID}")
    dashboard.raise_for_status()
    panels = verify_dashboard(dashboard.json(), expected)
    return {
        "version": health.json()["version"],
        "panels": panels,
        "data_source_uid": DS_UID,
    }


def wait_grafana(client, expected, timeout=60):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        try:
            return verify_grafana(client, expected)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (401, 403):
                raise ValueError(
                    "Grafana credentials were rejected; use the existing admin password."
                ) from None
            if exc.response.status_code not in (404, 500, 502, 503):
                raise
        except httpx.RequestError:
            pass
        sleep(1)
    raise RuntimeError("Grafana API or provisioned dashboard did not become available.")


def wait_rules(client, timeout=60):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        try:
            response = client.get("/api/v1/rules")
            response.raise_for_status()
            return alert_inventory(response.json())
        except (httpx.HTTPError, ValueError, KeyError):
            sleep(1)
    raise RuntimeError("Prometheus alert rules did not evaluate successfully.")


def run():
    from src.models.dataset import load_model_config
    from src.models.inference import smoke_reference_queries
    from src.models.prepare import write_report
    from src.utils.config import resolve_path

    password = os.environ.get("RECOMMENDIQ_GRAFANA_PASSWORD", "")
    if len(password) < 16:
        raise ValueError(
            "Set the existing Grafana admin password (at least 16 characters)."
        )
    settings = DashboardSettings(
        API_URL,
        os.environ.get("RECOMMENDIQ_BUNDLE_SHA256", ""),
        os.environ.get("RECOMMENDIQ_API_KEY") or None,
    )
    reports = resolve_path(load_model_config()["reports"]["directory"])
    output = reports / "observability_smoke.json"
    if output.exists():
        raise FileExistsError("Observability smoke evidence already exists.")
    monitoring_path = reports / "monitoring_smoke.json"
    queue_path = reports / "container_queue_benchmark.json"
    baseline_path = reports / "container_load_benchmark.json"
    container_path = reports / "container_smoke.json"
    api_path = reports / "api_smoke.json"
    portable_path = reports / "portable_inference_smoke.json"
    reference_path = reports / "final_catalog_validation_smoke.json"
    paths = (
        monitoring_path,
        queue_path,
        baseline_path,
        container_path,
        api_path,
        portable_path,
    )
    monitoring, queue, baseline, container, api, portable = [
        json.loads(path.read_text(encoding="utf-8")) for path in paths
    ]
    if (
        any(
            report["status"] != "passed"
            for report in (monitoring, queue, baseline, container, api, portable)
        )
        or monitoring["bundle_manifest_sha256"] != settings.bundle_sha256
        or queue["bundle_manifest_sha256"] != settings.bundle_sha256
        or portable["provenance"]["bundle_manifest_sha256"] != settings.bundle_sha256
        or not all(monitoring["acceptance"].values())
        or digest(queue_path) != monitoring["queue_benchmark_sha256"]
        or digest(baseline_path) != queue["baseline_sha256"]
        or digest(container_path) != queue["container_smoke_sha256"]
        or digest(api_path) != container["prior_api_smoke_sha256"]
        or digest(portable_path) != api["portable_smoke_sha256"]
        or digest(reference_path)
        != portable["provenance"]["validation_smoke_report_sha256"]
    ):
        raise ValueError("Frozen serving and monitoring evidence chain differs.")
    deployment = verify_deployment(monitoring["container_platform"])
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    cases = smoke_reference_queries(
        resolve_path(reference["artifact_directory"]), reference["artifact_shards"]
    )
    if len(cases) != 16:
        raise ValueError("Expected 16 frozen reference queries.")
    with RecommendIQClient(settings) as verify:
        model = verify.verify_model()
    headers = {"X-API-Key": settings.api_key} if settings.api_key else {}
    expected_dash = json.loads(DASH_PATH.read_text(encoding="utf-8"))
    phases = {}
    with (
        httpx.Client(
            base_url=API_URL,
            headers=headers,
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(30.0, connect=3.0),
            limits=httpx.Limits(max_connections=17, max_keepalive_connections=17),
        ) as client,
        httpx.Client(base_url=PROM_URL, trust_env=False, timeout=10.0) as prom,
        httpx.Client(
            base_url=GRAFANA_URL,
            auth=("admin", password),
            trust_env=False,
            timeout=10.0,
        ) as grafana,
    ):
        before = scrape(client)
        before_counts = collect_direct(before)
        collected_before = wait_matching(prom, before_counts)
        print("Prometheus collected baseline counters.", flush=True)
        targets = prom.get("/api/v1/targets")
        targets.raise_for_status()
        if not target_ready(targets.json()):
            raise ValueError(
                "Prometheus target is not healthy or expected target differs."
            )
        grafana_info = wait_grafana(grafana, expected_dash)
        prefix = f"/api/datasources/proxy/uid/{DS_UID}"
        if query(grafana, 'up{job="recommendiq"}', prefix) != 1:
            raise ValueError("Grafana proxy did not return a healthy target.")
        print(
            f"Grafana data source and {grafana_info['panels']} dashboard panels verified.",
            flush=True,
        )
        for name, level in (("within_capacity", 8), ("overload", 16), ("recovery", 1)):
            started = perf_counter()
            if level == 1:
                outcomes = sequential(client, model, cases)
                health = []
                duration = perf_counter() - started
            else:
                outcomes, health, duration = run_trial(client, model, cases, level)
            phases[name] = describe(outcomes, health, duration)
            print(
                f"{name}: {phases[name]['successes']}/16 successful; {phases[name]['busy_503']} busy",
                flush=True,
            )
        invalid = client.post("/v1/recommendations", json={"user_id": 0, "top_k": 10})
        after = scrape(client)
        after_counts = collect_direct(after)
        collected_after = wait_matching(prom, after_counts)
        grafana_counts = collect_prometheus(grafana, prefix)
        rule_states = wait_rules(prom)

    successes = sum(row["successes"] for row in phases.values())
    busy = sum(row["busy_503"] for row in phases.values())
    readiness = sum(row["health_probes"] for row in phases.values())
    deltas, checks = reconcile(before, after, successes, busy, 1, readiness)
    checks["expected_workload_outcomes"] = (
        invalid.status_code == 422
        and all(
            row["unexpected_failures"] == row["health_failures"] == 0
            for row in phases.values()
        )
        and phases["within_capacity"]["successes"]
        == phases["recovery"]["successes"]
        == 16
        and phases["overload"]["busy_503"] > 0
        and phases["overload"]["successes"] > 0
    )
    checks["prometheus_reconciles"] = (
        collected_before == before_counts and collected_after == after_counts
    )
    checks["grafana_proxy_reconciles"] = grafana_counts == after_counts
    checks["dashboard_provisioned"] = grafana_info["panels"] == len(
        expected_dash["panels"]
    )
    checks["alert_rules_evaluated"] = set(rule_states) == RULE_NAMES
    passed = all(checks.values())
    report = {
        "status": "passed" if passed else "failed",
        "task": "local_prometheus_grafana_collection_smoke",
        "bundle_manifest_sha256": settings.bundle_sha256,
        "monitoring_smoke_sha256": digest(monitoring_path),
        "deployment": deployment,
        "grafana": grafana_info,
        "alert_rule_states": rule_states,
        "dashboard_sha256": digest(DASH_PATH),
        "recommendation_attempts": 48,
        "phases": phases,
        "delta": deltas,
        "direct_final_counters": after_counts,
        "prometheus_final_counters": collected_after,
        "grafana_proxy_final_counters": grafana_counts,
        "acceptance": checks,
        "qualification": (
            "Local finite workload, direct scrape and collector/proxy reconciliation. "
            "No alert delivery, production SLO, independent model quality test, "
            "external network exposure, or Grafana visual rendering asserted."
        ),
    }
    write_report(report, output)
    print(
        json.dumps(
            {
                "status": report["status"],
                "grafana": grafana_info,
                "alert_rule_states": rule_states,
                "delta": deltas,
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
