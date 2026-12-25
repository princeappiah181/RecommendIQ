"""Validate deployed drift telemetry against the sealed 64-user replay."""

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic, perf_counter, sleep

import httpx
import numpy as np

from api.drift_monitored import STATUSES
from scripts.smoke_api import (
    checked_response,
    latency_summary,
    verify_http_recommendations,
)
from scripts.smoke_container import (
    API_URL,
    COMPOSE,
    docker_command,
    inspect_field,
    validate_isolation,
)
from scripts.smoke_monitoring import delta, metric, scrape
from scripts.smoke_observability import (
    DS_UID,
    GRAFANA_URL,
    PROM_URL,
    alert_inventory,
    dashboard_signature,
    target_ready,
    verify_observer,
)
from scripts.validate_live_drift import (
    PSI_PARITY_TOLERANCE,
    choose_users,
    load_replay,
    oracle,
)
from src.monitoring.drift import (
    COHORTS,
    SCORE,
    compare_window,
    digest,
    drift_status,
    read_json,
)
from src.monitoring.live_drift import OUTCOMES, load_serving_reference

ROOT = Path(__file__).resolve().parents[1]
DASH_UID = "recommendiq-drift"
DASH_PATH = ROOT / "deploy/observability/grafana/dashboards/drift.json"
RULES = {
    "RecommendIQDriftSnapshotUnavailable",
    "RecommendIQDriftCaptureErrors",
    "RecommendIQDriftCohortShift",
}
PREFIX = "recommendiq_drift_"
AGE = PREFIX + "window_age_seconds"
PROXY = f"/api/datasources/proxy/uid/{DS_UID}"


def verify_deployment(reference_pin):
    args = (
        "compose",
        "-f",
        str(COMPOSE),
        "-f",
        "compose.monitoring.yaml",
        "-f",
        "compose.observability.yaml",
        "-f",
        "compose.drift.yaml",
    )
    ids = {
        name: docker_command(*args, "ps", "-q", name)
        for name in (
            "api",
            "dashboard",
            "prometheus",
            "grafana",
        )
    }
    if any(not value or "\n" in value for value in ids.values()):
        raise ValueError("Expected exactly one running container per service.")
    api, ui = ids["api"], ids["dashboard"]
    if any(inspect_field(c, ".State.Health.Status") != "healthy" for c in (api, ui)):
        raise ValueError("API and dashboard must be healthy.")
    if (
        inspect_field(api, ".Config.Cmd")
        != [
            "python",
            "-m",
            "uvicorn",
            "api.drift_monitored:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--workers",
            "1",
            "--no-access-log",
        ]
        or inspect_field(api, ".Config.Image") != "recommendiq-api:phase9f2b"
    ):
        raise ValueError("Unexpected drift API entry point.")
    mounts = inspect_field(api, ".Mounts")
    extra = [row for row in mounts if row["Destination"] == "/drift/reference.json"]
    if len(extra) != 1 or extra[0]["Type"] != "bind" or extra[0]["RW"]:
        raise ValueError("Drift reference must be mounted read-only.")
    validate_isolation(
        [row for row in mounts if row["Destination"] != "/drift/reference.json"],
        inspect_field(api, ".NetworkSettings.Ports"),
        inspect_field(ui, ".Mounts"),
        inspect_field(api, ".HostConfig.ReadonlyRootfs"),
        inspect_field(ui, ".HostConfig.ReadonlyRootfs"),
        (inspect_field(api, ".Config.User"), inspect_field(ui, ".Config.User")),
    )
    if inspect_field(ui, ".HostConfig.NetworkMode") != "container:" + inspect_field(
        api, ".Id"
    ):
        raise ValueError("Dashboard network namespace differs.")
    mounted_hash = docker_command(
        "exec",
        api,
        "python",
        "-c",
        "import hashlib; from pathlib import Path; print(hashlib.sha256(Path('/drift/reference.json').read_bytes()).hexdigest())",
    )
    if mounted_hash != reference_pin:
        raise ValueError("Mounted reference digest differs.")
    verify_observer(
        ids["prometheus"],
        "prom/prometheus:v3.13.7",
        19090,
        9090,
        {
            "/etc/prometheus": ("bind", False),
            "/etc/recommendiq-drift": ("bind", False),
            "/prometheus": ("volume", True),
        },
    )
    verify_observer(
        ids["grafana"],
        "grafana/grafana:13.4.1-ubuntu",
        13000,
        3000,
        {
            "/etc/grafana/provisioning": ("bind", False),
            "/etc/grafana/dashboards": ("bind", False),
            "/var/lib/grafana": ("volume", True),
        },
    )


def series_key(name, labels=()):
    if not labels:
        return name
    return (
        name + "{" + ",".join(f'{key}="{value}"' for key, value in sorted(labels)) + "}"
    )


def vector_samples(document):
    """Convert the exact single-target drift vector to the API metric keys."""
    if (
        document.get("status") != "success"
        or document["data"]["resultType"] != "vector"
    ):
        raise ValueError("Expected successful Prometheus drift vector.")
    result = {}
    for item in document["data"]["result"]:
        labels = dict(item["metric"])
        name = labels.pop("__name__")
        if (
            not name.startswith(PREFIX)
            or labels.pop("job") != "recommendiq"
            or labels.pop("instance") != "api:8000"
        ):
            raise ValueError("Unexpected drift target or metric.")
        timestamp, raw = item["value"]
        value = float(raw)
        key = series_key(name, labels.items())
        if (
            key in result
            or not math.isfinite(value)
            or value < 0
            or not math.isfinite(float(timestamp))
        ):
            raise ValueError("Invalid or duplicate drift vector sample.")
        result[key] = value
    return result


def drift_only(samples):
    return {key: value for key, value in samples.items() if key.startswith(PREFIX)}


def matching(actual, expected):
    # Window age increases between scrapes; compare other series exactly up to
    # float text serialization error. Do not ignore a missing or stale series.
    return (
        set(actual) == set(expected)
        and AGE in actual
        and 0 <= actual[AGE] < expected[PREFIX + "window_seconds"]
        and all(
            math.isclose(actual[key], value, rel_tol=1e-12, abs_tol=1e-12)
            for key, value in expected.items()
            if key != AGE
        )
    )


def collect(client, prefix=""):
    response = client.get(
        prefix + "/api/v1/query",
        params={"query": '{job="recommendiq",__name__=~"recommendiq_drift_.*"}'},
    )
    response.raise_for_status()
    return vector_samples(response.json())


def wait_collected(client, expected, prefix="", timeout=45):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        try:
            actual = collect(client, prefix)
            if matching(actual, expected):
                return True
        except (httpx.HTTPError, ValueError, KeyError):
            pass
        sleep(1)
    raise RuntimeError("Observer did not collect the complete expected drift vector.")


def check_initial(samples):
    return (
        metric(samples, "drift_snapshot_ok") == 1
        and metric(samples, "drift_window_generation") == 1
        and metric(samples, "drift_window_age_seconds") < 300
        and all(
            metric(samples, "drift_cohort_users", (("cohort", cohort),)) == 0
            for cohort in COHORTS
        )
        and all(
            metric(samples, "drift_cohort_ready", (("cohort", cohort),)) == 0
            for cohort in COHORTS
        )
        and all(
            metric(samples, "drift_observations_total", (("outcome", reason),)) == 0
            for reason in OUTCOMES
        )
        and not any(
            key.startswith((PREFIX + "psi{", PREFIX + "status_count{"))
            for key in samples
        )
    )


def compare_drift(samples, expected, predictors):
    differences, inventory, counts = {}, {}, {}
    keys = set()
    for cohort in COHORTS:
        labels = (("cohort", cohort),)
        if (
            metric(samples, "drift_cohort_ready", labels) != 1
            or metric(samples, "drift_cohort_users", labels)
            != expected[cohort]["users"]
            or metric(samples, "drift_candidate_rows", labels)
            != expected[cohort]["rows"]
        ):
            raise ValueError("Drift cohort inventory differs from offline replay.")
        values = {}
        for name in (*predictors, SCORE):
            tags = (*labels, ("distribution", name))
            keys.add(series_key(PREFIX + "psi", tags))
            values[name] = metric(samples, "drift_psi", tags)
        differences[cohort] = max(
            abs(value - expected[cohort]["metrics"][name]["psi"])
            for name, value in values.items()
        )
        counts[cohort] = {
            status: int(
                metric(samples, "drift_status_count", (*labels, ("status", status)))
            )
            for status in STATUSES
        }
        computed = {
            status: sum(drift_status(value) == status for value in values.values())
            for status in STATUSES
        }
        if counts[cohort] != computed:
            raise ValueError("Status count differs from the exported PSI distribution.")
        inventory[cohort] = expected[cohort]["rows"]
    if {key for key in samples if key.startswith(PREFIX + "psi{")} != keys:
        raise ValueError("Unexpected drift distribution labels.")
    return differences, counts, inventory


def check_rules(client):
    response = client.get("/api/v1/rules")
    response.raise_for_status()
    document = response.json()
    operational = alert_inventory(document)
    rules = [
        rule
        for group in document["data"]["groups"]
        if group["name"] == "recommendiq-drift"
        for rule in group["rules"]
    ]
    if (
        len(rules) != len(RULES)
        or {rule["name"] for rule in rules} != RULES
        or any(rule["type"] != "alerting" or rule["health"] != "ok" for rule in rules)
    ):
        raise ValueError("Expected seven healthy serving and drift alert rules.")
    return {**operational, **{rule["name"]: rule["state"] for rule in rules}}


def check_dashboard(client):
    health = client.get("/api/health")
    health.raise_for_status()
    source = client.get(f"/api/datasources/uid/{DS_UID}")
    source.raise_for_status()
    if source.json()["url"] != "http://prometheus:9090":
        raise ValueError("Grafana data source differs.")
    response = client.get(f"/api/dashboards/uid/{DASH_UID}")
    response.raise_for_status()
    body = response.json()
    expected = read_json(DASH_PATH)
    if (
        not body["meta"].get("provisioned")
        or body["dashboard"]["uid"] != DASH_UID
        or body["dashboard"]["title"] != expected["title"]
        or dashboard_signature(body["dashboard"]) != dashboard_signature(expected)
    ):
        raise ValueError("Provisioned drift dashboard differs.")
    return {"version": health.json()["version"], "panels": len(expected["panels"])}


def wait_verified(function, client, timeout=45):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        try:
            return function(client)
        except (httpx.HTTPError, ValueError, KeyError):
            sleep(1)
    raise RuntimeError("Expected provisioned observability resources are not healthy.")


def full_query(client, user, expected):
    started = perf_counter()
    result = checked_response(
        client.post(
            "/v1/recommendations",
            json={"user_id": user, "top_k": 200},
        )
    )
    elapsed = 1000 * (perf_counter() - started)
    difference = verify_http_recommendations(result, expected, user)
    return difference, elapsed, result["inference_ms"], result["recommendations"][:10]


def run():
    pin = os.environ.get("RECOMMENDIQ_BUNDLE_SHA256")
    reference_pin = os.environ.get("RECOMMENDIQ_DRIFT_REFERENCE_SHA256", "")
    password = os.environ.get("RECOMMENDIQ_GRAFANA_PASSWORD", "")
    if not password or not reference_pin:
        raise ValueError(
            "Set the existing Grafana password and trusted drift reference pin."
        )
    replay = load_replay(pin)
    directory = replay["destination"]
    output = directory / "http_observability_smoke.json"
    if output.exists():
        raise FileExistsError("Preserve the existing drift HTTP evidence.")
    local_path = directory / "local_live_smoke.json"
    previous = read_json(local_path)
    if (
        previous["status"] != "passed"
        or not all(previous["acceptance"].values())
        or previous["bundle_manifest_sha256"] != pin
        or previous["reference_sha256"] != reference_pin
        or previous["query_users"] != 64
    ):
        raise ValueError("Validated local observer evidence is required.")
    reference = load_serving_reference(
        directory / "reference.json", reference_pin, pin, replay["predictors"]
    )
    users = choose_users(replay)
    expected = compare_window(
        replay["columns"],
        replay["users"],
        replay["cold"],
        np.isin(replay["users"], users),
        reference["reference"],
    )
    cases = [(user, oracle(replay, user)) for user in users]
    verify_deployment(reference_pin)
    headers = (
        {"X-API-Key": key} if (key := os.environ.get("RECOMMENDIQ_API_KEY")) else {}
    )
    with (
        httpx.Client(
            base_url=API_URL,
            headers=headers,
            trust_env=False,
            timeout=30,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=8),
        ) as client,
        httpx.Client(base_url=PROM_URL, trust_env=False, timeout=10) as prom,
        httpx.Client(
            base_url=GRAFANA_URL, auth=("admin", password), trust_env=False, timeout=10
        ) as grafana,
    ):
        if checked_response(client.get("/v1/model"))["bundle_manifest_sha256"] != pin:
            raise ValueError("HTTP model pin differs.")
        initial = scrape(client)
        if not check_initial(initial):
            raise ValueError(
                "Restart the API and dashboard before smoke; no other recommendations may run."
            )
        wait_collected(prom, drift_only(initial))
        target = prom.get("/api/v1/targets")
        target.raise_for_status()
        if not target_ready(target.json()):
            raise ValueError("Prometheus target not healthy.")
        dashboard = wait_verified(check_dashboard, grafana)
        print(
            "Verified fresh window, Prometheus target and drift dashboard.", flush=True
        )
        results = []
        for user, oracle_values in cases:
            results.append(full_query(client, user, oracle_values))
            if len(results) % 16 == 0:
                print(f"Verified {len(results)}/64 complete HTTP queries.", flush=True)
        measured = scrape(client)
        differences, counts, inventory = compare_drift(
            measured, expected, replay["predictors"]
        )
        # Repeat four short requests and then burst eight full requests to test
        # prefix parity and duplicate handling under the existing bounded queue.
        for (user, _), result in zip(cases[:4], results[:4], strict=True):
            payload = checked_response(
                client.post("/v1/recommendations", json={"user_id": user, "top_k": 10})
            )
            if payload["recommendations"] != result[3]:
                raise ValueError("Repeated top-k results differ.")
        started = perf_counter()
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(full_query, client, user, values)
                for user, values in cases[:8]
            ]
            burst = [future.result() for future in futures]
        burst_seconds = perf_counter() - started
        after = scrape(client)
        collected = wait_collected(prom, drift_only(after))
        proxied = wait_collected(grafana, drift_only(after), PROXY)
        rules = wait_verified(check_rules, prom)

    outcomes = {
        reason: delta(
            initial, after, "drift_observations_total", (("outcome", reason),)
        )
        for reason in OUTCOMES
    }
    distribution_prefixes = (
        PREFIX + "psi{",
        PREFIX + "status_count{",
        PREFIX + "cohort_users{",
        PREFIX + "candidate_rows{",
    )

    def filtered(samples):
        return {
            key: value
            for key, value in samples.items()
            if key.startswith(distribution_prefixes)
        }

    checks = {
        "all_http_recommendations_match": len(results) == 64 and len(burst) == 8,
        "all_cohorts_ready_and_conserved": inventory
        == {"all": 12800, "warm": 6400, "cold": 6400},
        "psi_matches_offline_replay": max(differences.values()) <= PSI_PARITY_TOLERANCE,
        "distinct_users_and_duplicates": outcomes
        == dict.fromkeys(OUTCOMES, 0) | {"observed": 64, "duplicate": 12},
        "duplicate_requests_preserve_distributions": filtered(after)
        == filtered(measured),
        "window_not_rotated": metric(initial, "drift_window_generation")
        == metric(after, "drift_window_generation")
        == 1,
        "queue_and_http_counters_reconcile": (
            delta(
                initial,
                after,
                "http_requests_total",
                (("route", "recommendations"), ("status", "200")),
            )
            == 76
            and delta(initial, after, "inference_started_total")
            == delta(initial, after, "inference_completed_total")
            == 76
            and delta(initial, after, "queue_wait_seconds_count") == 76
            and metric(after, "queue_pending") == metric(after, "inference_active") == 0
        ),
        "prometheus_exact_drift_vector": collected,
        "grafana_proxy_exact_drift_vector": proxied,
        "grafana_dashboard_provisioned": dashboard["panels"]
        == len(read_json(DASH_PATH)["panels"]),
        "operational_and_drift_rules_healthy": len(rules) == 7,
        "fixed_cardinality": len(drift_only(after)) == 227,
    }
    report = {
        "status": "passed" if all(checks.values()) else "failed",
        "bundle_manifest_sha256": pin,
        "reference_sha256": reference_pin,
        "local_smoke_sha256": digest(local_path),
        "query_users": 64,
        "unique_candidate_rows": inventory,
        "maximum_http_score_absolute_difference": max(
            row[0] for row in results + burst
        ),
        "maximum_absolute_psi_difference": differences,
        "status_counts": counts,
        "observations": outcomes,
        "drift_metric_sample_count": len(drift_only(after)),
        "sequential_http_latency_ms": latency_summary([row[1] for row in results]),
        "sequential_engine_latency_ms": latency_summary([row[2] for row in results]),
        "concurrent_duplicate_burst": {
            "concurrency": 8,
            "successful_requests": len(burst),
            "elapsed_seconds": round(burst_seconds, 4),
            "http_latency_ms": latency_summary([row[1] for row in burst]),
        },
        "grafana": dashboard,
        "alert_rule_states": rules,
        "acceptance": checks,
        "qualification": "Sealed historical label-free HTTP replay; eight concurrent duplicate requests check queue integration, not a sustained load benchmark. Alert rule health does not prove real drift or model degradation.",
    }
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(report, indent=2))
    return all(checks.values())


if __name__ == "__main__":
    if not run():
        raise SystemExit(1)
