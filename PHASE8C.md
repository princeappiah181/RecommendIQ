# RecommendIQ — Phase 8C: FastAPI service

Phase 8B passed with a 247.53 MiB immutable serving bundle, exact parity
on 3,200 candidates, 56.21 ms sequential median local inference, 76.80 ms
p95 and 0.3815 s startup. This phase introduces a versioned HTTP interface
without retraining, changing weights, or accessing training Parquet or
evaluation interactions at serving time.

## Install

From the existing RecommendIQ project root, extract this package with
`unzip -n` so that existing files are not overwritten. Keep the existing
`api/__init__.py` and `scripts/__init__.py`.

    uv add fastapi 'pydantic>=2,<3' uvicorn
    uv add --dev httpx

The model artifact verifies dependency versions; retain the existing
locked NumPy, scikit-learn, XGBoost, DuckDB and related model dependencies.
Inspect `git diff -- uv.lock pyproject.toml` after installation. Do not
upgrade model dependencies merely to satisfy an API dependency.

    uv run ruff check --fix api/main.py api/schemas.py api/settings.py scripts/smoke_api.py tests/test_api.py tests/test_smoke_api.py
    uv run ruff format api/main.py api/schemas.py api/settings.py scripts/smoke_api.py tests/test_api.py tests/test_smoke_api.py
    uv run ruff check .
    uv run python -m pytest tests/test_api.py tests/test_smoke_api.py -q
    uv run python -m pytest tests/ -q

## Start local serving — terminal 1

    export RECOMMENDIQ_BUNDLE_SHA256=d744f09cc9d355e1a66e477167c1676d8f7ec1948f9c5c7bd0a115ee342096bc
    uv run uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log

The digest above is the trusted manifest from the user's successful Phase
8B build. If the bundle was deliberately moved, set
RECOMMENDIQ_BUNDLE_DIR to its actual directory. Do not bypass the digest
pin when loading a joblib file. Do not use reload or multiple workers
for the initial measurements.

The API starts one engine per process, verifies its trusted bundle before
readiness, opens and uses the connection on one dedicated inference
thread, and closes the engine on shutdown. One in-flight inference is
allowed per process. Overlapping inference requests receive HTTP 503
and Retry-After: 1 rather than queue indefinitely. Health endpoints
do not call the engine. Engine startup failure prevents ready serving.

## Query the service — terminal 2

    curl -fsS http://127.0.0.1:8000/health/live
    curl -fsS http://127.0.0.1:8000/health/ready
    curl -fsS http://127.0.0.1:8000/v1/model

    curl -fsS -X POST http://127.0.0.1:8000/v1/recommendations \
      -H 'Content-Type: application/json' \
      -d '{"user_id":3799,"top_k":10}' | python -m json.tool

    curl -fsS -X POST http://127.0.0.1:8000/v1/recommendations \
      -H 'Content-Type: application/json' \
      -d '{"user_id":200949,"top_k":10}' | python -m json.tool

Interactive documentation: http://127.0.0.1:8000/docs

The request accepts a positive 32-bit integer user_id and a strict
integer top_k between 1 and 200 (default 10). The response includes
ranked movie IDs, titles, genres, retrieval and final ranks, final
within-query scores, frozen query timestamp, user cold-start status,
candidate count, bundle version and engine latency. Scores are ranking
scores, not probabilities or predicted ratings. Training history and
raw ranker scores are not returned.

## HTTP smoke validation

With the server running, execute this from the same project root:

    uv run python -m scripts.smoke_api

This requires the Phase 8B portable smoke report and the existing sealed
Phase 7A label-free validation smoke score shards. It verifies the live
bundle metadata and compares all 3,200 candidate IDs, retrieval ranks,
recommendation ranks and final scores from 16 full HTTP responses
(8 warm, 8 cold), as well as repeat/top-K prefix stability, unseen-user
fallback and invalid request rejection. It records HTTP round-trip
latency separately from the engine latency. This is a sequential
loopback benchmark, not a remote or concurrent production load test.

On success, it publishes reports/models/api_smoke.json. It refuses to
overwrite an existing report. Do not remove or rewrite prior evidence
to force a passing check. Investigate any parity mismatch.

## Access boundaries and logging

The unauthenticated mode is for a private loopback development server
only. An optional RECOMMENDIQ_API_KEY environment variable (minimum 16
characters) enables header-based access on the two model endpoints.
Set it in both the server and smoke client's environment if using it.
Never commit or paste credentials in a report. Readiness and liveness
remain accessible; their responses contain no user data. API-key
authorization is service-level, not per-user access control. Do not
publish an endpoint that exposes arbitrary user IDs without designing
appropriate authorization. Public deployment also requires HTTPS,
network controls, usage limits and a privacy/licensing review.

Structured request logs include route, status, latency and generated
request ID; avoid access logs or middleware that dumps query bodies,
user IDs, training histories or secrets. The package contains no model,
user history, serving database or credential files.

## Commit after the real integration passes

    git add api/main.py api/schemas.py api/settings.py scripts/smoke_api.py \
        tests/test_api.py tests/test_smoke_api.py PHASE8C.md pyproject.toml uv.lock
    git add -f reports/models/api_smoke.json
    git commit -m "Serve frozen recommendation policy through a validated FastAPI interface"
    git push origin main

Keep models/serving/ ignored. Check git status first.

## Verification performed during packaging

18 isolated tests passed against FastAPI's HTTP test client and the smoke
oracle with an injected deterministic engine. They cover lifecycle,
request validation, metadata, auth, busy handling, error sanitization,
cold fallback and rejection of mismatched oracle data. The packaging
environment does not contain your actual full serving bundle or model
dependencies. Real inference and HTTP latency parity remain to be
verified on your Mac. Ruff was unavailable in the packaging environment.
