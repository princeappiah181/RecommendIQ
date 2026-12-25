# RecommendIQ — Phase 9A: Local Docker deployment

## Objective

Phase 8D passed 562 repository tests and live warm, cold and previously
unseen user requests. This phase packages the unchanged API and dashboard
into separate Linux containers, retaining the exact frozen 1.0.0 serving
bundle and the existing application and dashboard dependency locks.

The backend image uses the root uv.lock; the frontend uses dashboard/uv.lock.
Neither image contains the private 247.53 MiB bundle, training/validation/test
data, experiment reports, local virtual environments or Git history.
Dockerfile-specific ignore files limit the build context. The API mounts the
existing bundle read-only at /bundle. It verifies the pinned manifest before
deserializing the model, and retains the Phase 8 runtime-version checks.
Neither service runs as root; the container root filesystems are read-only.
The only writable runtime area is private temporary storage.

For this **local demonstration**, the dashboard joins the API service's
network namespace. This keeps its existing loopback-only HTTP client
unchanged. This is not host networking and is not a scalable cloud
architecture. Both ports are published on the host's loopback only.
The API can therefore be inspected from the Mac while remaining a local
development service. Later hosted deployment needs independent service
networking, per-user authorization, HTTPS, privacy/licensing review and
monitoring. Do not expose these ports publicly.

## Install

From the RecommendIQ root:

    unzip -n ~/Downloads/RecommendIQ_phase9a.zip

Confirm Docker Desktop is running before continuing:

    docker version
    docker compose version

Use a current Docker Desktop with Compose v2 and a Linux ARM64 engine
on Apple Silicon. Do not force linux/amd64 or replace locked dependencies
simply to make a build succeed. The native Linux wheel availability,
system libraries, and joblib cross-platform compatibility have to pass
real verification. In case of an incompatibility, retain all previous
artifacts and investigate the exact error independently.

The Dockerfiles pin uv 0.13.16, as previously reported on the Mac.
The Python base tag fixes Python minor version and Debian distribution,
not an immutable image digest; the smoke report records built image IDs.
Root and dashboard dependency versions are locked. Base images and
packages must be obtainable from the registries during build.
The API installs libgomp1 and libstdc++6 for CPU scientific wheels.
Allow sufficient Docker Desktop memory and image/disk capacity.

## Run isolated tests

    uv run ruff check --fix scripts/smoke_container.py tests/test_container_packaging.py
    uv run ruff format scripts/smoke_container.py tests/test_container_packaging.py
    uv run ruff check .
    uv run python -m pytest tests/test_container_packaging.py -q
    uv run python -m pytest tests/ -q

Expected 9 new isolated tests and 571 total tests if nothing else changed.
The static tests do not require Docker.

## Build and start

From the repository root:

    export RECOMMENDIQ_BUNDLE_SHA256=d744f09cc9d355e1a66e477167c1676d8f7ec1948f9c5c7bd0a115ee342096bc

Confirm the trusted existing model is present and the dependency locks exist:

    ls -lh models/serving/recommendiq_frozen_v1/manifest.json
    ls -lh uv.lock dashboard/uv.lock

Optional: if API-key mode is already enabled, set the same
RECOMMENDIQ_API_KEY in the Compose terminal's environment. Never place
secrets in Git or paste them into the smoke report. Compose's quiet
configuration validation avoids printing environment values.

    docker compose -f compose.recommendiq.yaml config --quiet
    docker compose -f compose.recommendiq.yaml build

Then:

    docker compose -f compose.recommendiq.yaml up -d --wait --wait-timeout 180
    docker compose -f compose.recommendiq.yaml ps

The two services should be healthy. Starting the API first and waiting
for successful health checks avoids racing dashboard requests.

Host URLs (different from the previous native 8000/8501 ports):

- http://127.0.0.1:18000/health/ready
- http://127.0.0.1:18000/docs
- http://127.0.0.1:18501/

You can leave the native services running for comparison or stop them to
reduce resource use. A failed startup is a failed acceptance gate, not a
reason to bypass version checking or checksum validation.

## Container parity benchmark

    curl -fsS http://127.0.0.1:18000/health/ready
    curl -fsS http://127.0.0.1:18501/_stcore/health
    uv run python -m scripts.smoke_container

The benchmark requires the existing Phase 8B/8C smoke reports and sealed
Phase 7A label-free score shards on the host. Those reports and score
shards are not copied into the containers.

The script inspects the two live Compose services, verifies they are
healthy, non-root, read-only, share the intended private namespace, and
have exactly the local port bindings and read-only API model mount.
It then verifies the API's model metadata and repeats the same 16
warm/cold full-ranking reference queries from Phase 8C. It preserves
the earlier score comparison tolerance and evaluates the 3,200
candidate keys, rankings and final scores, top-K prefix and unseen-user
fallback. It checks invalid-request rejection and dashboard HTTP health.
It records the Linux architecture, image IDs and latency comparison
against the previous native API benchmark.

On success it saves reports/models/container_smoke.json without
overwriting any previous report. Container timing is another sequential
localhost sample, not production throughput or remote network latency.
If cross-platform parity fails, do not rewrite the reference or
tolerances. Report the failing check and investigate.

Also visit http://127.0.0.1:18501/ and repeat the three user scenarios
(3799, 290, 200949). The dashboard health check only proves its server
is responding; these interactive checks validate its real integration.

## Shutdown and diagnostics

    docker compose -f compose.recommendiq.yaml logs --tail 80 api dashboard
    docker compose -f compose.recommendiq.yaml down

The shutdown removes these containers and the Compose network but not
the host serving bundle or the image cache. If an API container is
recreated, recreate the dashboard as well because they share a
network namespace.

## Commit after successful real container smoke

    git add deploy/Dockerfile.api deploy/Dockerfile.api.dockerignore \
        deploy/Dockerfile.dashboard deploy/Dockerfile.dashboard.dockerignore \
        compose.recommendiq.yaml scripts/smoke_container.py \
        tests/test_container_packaging.py PHASE9A.md
    git add -f reports/models/container_smoke.json
    git commit -m "Containerize frozen recommendation API and dashboard with Linux parity checks"
    git push origin main

The runtime bundle is private and must remain ignored and never be
pushed to a public image registry. The Docker deployment is a local
engineering milestone, not public production readiness.

## Packaging verification

9 isolated configuration/isolation tests passed and Python source compiled.
Docker, Docker Compose, the live bundle and the actual user dependency locks
were unavailable in the packaging environment. The image builds, Compose
health, Linux numerical compatibility and live dashboard behavior must be
verified on the Mac. Ruff was unavailable during packaging.
