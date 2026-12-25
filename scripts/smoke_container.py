"""Verify local Compose isolation and frozen ranking parity on Linux containers."""

import json
import os
import subprocess
from pathlib import Path
from time import perf_counter

import httpx

from dashboard.client import DashboardSettings, RecommendIQClient
from scripts.smoke_api import digest, latency_summary, verify_http_recommendations

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "compose.recommendiq.yaml"
API_URL = "http://127.0.0.1:18000"
DASHBOARD_URL = "http://127.0.0.1:18501"


def docker_command(*args):
    """Only inspect known local Compose services; never report environment values."""
    try:
        result = subprocess.run(
            ["docker", *args],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError(
            "Docker inspection failed. Confirm Compose services are healthy."
        ) from None
    return result.stdout.strip()


def inspect_field(container, field):
    return json.loads(
        docker_command("inspect", "--format", "{{json " + field + "}}", container)
    )


def validate_isolation(
    mounts, ports, dashboard_mounts, api_readonly, ui_readonly, users
):
    """Reject persistent write access, public listening ports and UI artifact mounts."""
    expected_ports = {
        "8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "18000"}],
        "8501/tcp": [{"HostIp": "127.0.0.1", "HostPort": "18501"}],
    }
    persistent = [mount for mount in mounts if mount.get("Type") in {"bind", "volume"}]
    ui_persistent = [
        mount for mount in dashboard_mounts if mount.get("Type") in {"bind", "volume"}
    ]
    if (
        len(persistent) != 1
        or persistent[0].get("Type") != "bind"
        or persistent[0].get("Destination") != "/bundle"
        or persistent[0].get("RW") is not False
        or ui_persistent
        or not api_readonly
        or not ui_readonly
        or users != ("10001:10001", "10001:10001")
        or {key: value for key, value in ports.items() if value} != expected_ports
    ):
        raise ValueError(
            "Container isolation or port configuration differs from the local contract."
        )


def verify_compose():
    api = docker_command("compose", "-f", str(COMPOSE), "ps", "-q", "api")
    ui = docker_command("compose", "-f", str(COMPOSE), "ps", "-q", "dashboard")
    if not api or not ui or "\n" in api or "\n" in ui:
        raise ValueError("Expected one running container per Compose service.")
    if any(
        inspect_field(container, ".State.Health.Status") != "healthy"
        for container in (api, ui)
    ):
        raise ValueError("Both Compose services must be healthy.")
    validate_isolation(
        inspect_field(api, ".Mounts"),
        inspect_field(api, ".NetworkSettings.Ports"),
        inspect_field(ui, ".Mounts"),
        inspect_field(api, ".HostConfig.ReadonlyRootfs"),
        inspect_field(ui, ".HostConfig.ReadonlyRootfs"),
        (inspect_field(api, ".Config.User"), inspect_field(ui, ".Config.User")),
    )
    network = inspect_field(ui, ".HostConfig.NetworkMode")
    actual_api_id = inspect_field(api, ".Id")
    if network != f"container:{actual_api_id}":
        raise ValueError("Dashboard is not sharing the expected API network namespace.")
    images = {
        name: inspect_field(container, ".Image")
        for name, container in (("api", api), ("dashboard", ui))
    }
    platform = json.loads(
        docker_command("image", "inspect", "--format", "{{json .Os}}", images["api"])
    )
    arch = json.loads(
        docker_command(
            "image", "inspect", "--format", "{{json .Architecture}}", images["api"]
        )
    )
    if platform != "linux":
        raise ValueError("Expected a Linux serving container.")
    return {"images": images, "api_os": platform, "api_architecture": arch}


def run():
    """Compare the same sealed HTTP references used before containerization."""
    from src.models.dataset import load_model_config
    from src.models.inference import smoke_reference_queries
    from src.models.prepare import write_report
    from src.utils.config import resolve_path

    started = perf_counter()
    settings = DashboardSettings(
        API_URL,
        os.environ.get("RECOMMENDIQ_BUNDLE_SHA256", ""),
        os.environ.get("RECOMMENDIQ_API_KEY") or None,
    )
    reports = resolve_path(load_model_config()["reports"]["directory"])
    path = reports / "container_smoke.json"
    if path.exists():
        raise FileExistsError("Container smoke report already exists; preserve it.")
    api_path = reports / "api_smoke.json"
    portable_path = reports / "portable_inference_smoke.json"
    reference_path = reports / "final_catalog_validation_smoke.json"
    api = json.loads(api_path.read_text(encoding="utf-8"))
    portable = json.loads(portable_path.read_text(encoding="utf-8"))
    provenance = portable["provenance"]
    if (
        api["status"] != "passed"
        or portable["status"] != "passed"
        or api["bundle_manifest_sha256"] != settings.bundle_sha256
        or provenance["bundle_manifest_sha256"] != settings.bundle_sha256
        or api["candidate_key_mismatches"] != 0
        or api["recommendation_rank_mismatches"] != 0
        or digest(portable_path) != api["portable_smoke_sha256"]
        or digest(reference_path) != provenance["validation_smoke_report_sha256"]
    ):
        raise ValueError(
            "Existing Phase 8 reference chain does not match the trusted bundle."
        )

    containers = verify_compose()
    prior = json.loads(reference_path.read_text(encoding="utf-8"))
    cases = smoke_reference_queries(
        resolve_path(prior["artifact_directory"]), prior["artifact_shards"]
    )
    if len(cases) != 16:
        raise ValueError("Expected the same eight warm and eight cold reference users.")
    rows, maximum_difference = 0, 0.0
    http_times, engine_times = [], []
    first = None
    with RecommendIQClient(settings) as client:
        model = client.verify_model()
        for user, expected in cases:
            timed = client.recommend(user, 200, model)
            result = timed.response
            maximum_difference = max(
                maximum_difference,
                verify_http_recommendations(result.model_dump(), expected, user),
            )
            rows += result.returned_count
            http_times.append(timed.http_ms)
            engine_times.append(result.inference_ms)
            if first is None:
                first = result.recommendations
            print(f"User {user}: {timed.http_ms:.2f} ms HTTP; container parity passed")
        short = client.recommend(cases[0][0], 10, model).response
        if short.recommendations != first[:10]:
            raise ValueError("Container top-K prefix differs.")
        unseen = int(provenance["max_training_user_id"]) + 1
        cold = client.recommend(unseen, 10, model).response
        if (
            not cold.user_is_cold
            or cold.retrieval_personalized
            or cold.returned_count != 10
        ):
            raise ValueError("Container cold-start fallback differs.")
    if rows != 3200:
        raise ValueError("Container parity reference count differs.")
    headers = {"X-API-Key": settings.api_key} if settings.api_key else {}
    with httpx.Client(timeout=10, trust_env=False, headers=headers) as http:
        invalid = http.post(
            f"{API_URL}/v1/recommendations", json={"user_id": 0, "top_k": 10}
        )
        if invalid.status_code != 422:
            raise ValueError("Container failed API request validation.")
    # The dashboard is a separate HTTP service; never forward the model API key.
    with httpx.Client(timeout=10, trust_env=False) as http:
        dashboard = http.get(f"{DASHBOARD_URL}/_stcore/health")
        if dashboard.status_code != 200:
            raise ValueError("Container dashboard health endpoint failed.")
    report = {
        "status": "passed",
        "task": "local_linux_container_frozen_http_smoke",
        "bundle_manifest_sha256": settings.bundle_sha256,
        "prior_api_smoke_sha256": digest(api_path),
        "container_platform": containers,
        "read_only_bundle_verified": True,
        "non_root_read_only_services_verified": True,
        "loopback_host_ports_verified": True,
        "dashboard_health_passed": True,
        "reference_queries": len(cases),
        "reference_candidate_rows": rows,
        "candidate_key_mismatches": 0,
        "recommendation_rank_mismatches": 0,
        "maximum_final_score_absolute_difference": maximum_difference,
        "top_k_prefix_parity": True,
        "unseen_user_fallback_passed": True,
        "invalid_request_rejected": True,
        "http_latency_ms": latency_summary(http_times),
        "engine_latency_ms": latency_summary(engine_times),
        "native_http_baseline_latency_ms": api["http_latency_ms"],
        "latency_qualification": (
            "16 sequential local Docker host-port requests, full JSON responses; "
            "separate runs, not concurrent load or remote network latency."
        ),
        "elapsed_seconds": round(perf_counter() - started, 4),
    }
    write_report(report, path)
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
