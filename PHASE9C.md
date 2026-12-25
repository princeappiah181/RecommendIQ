# RecommendIQ — Phase 9C: Bounded FIFO admission

## Motivation

Phase 9B measured 960 attempts on the single-worker Linux ARM64 deployment.
There were 372 successful recommendations and 588 standardized HTTP 503
responses, zero unexpected failures, 372 successful readiness probes and
16/16 successful post-load recovery requests. The success rates at
concurrency 1, 2, 4, 8, 16 were 100%, 50%, 25%, 12.5%, 6.25%.
Accepted throughput ranged from 14.13 to 16.25 recommendations/s.
The baseline was intentionally rejecting overlapping valid requests.

Phase 9C evaluates a fixed, explicit admission policy: one active inference,
at most seven waiting requests, FIFO scheduling, and a one-second maximum
waiting time. Rejection uses the unchanged HTTP 503 contract with
Retry-After: 1. Request execution is not time-limited by the queue deadline.
The queue is process-local and is not a distributed scheduler.

The original API and Compose file are unchanged. The opt-in
`api.queued:app` entry point composes the existing application lifespan
with a loop-owned queue runtime. The pinned bundle, model policies, response
schema, auth, readiness, logging, dedicated worker, and dashboard remain
unchanged. No model retraining, caching, extra worker, or external service
is introduced. An authenticated `/v1/admission` endpoint exposes aggregate
process-local admission counters; it contains no user IDs or model inputs.

A cancelled HTTP task that is waiting releases its queue position; a
cancelled task already executing does not release its worker until the
underlying future completes. Client-side timeouts do not guarantee that
the server receives cancellation. Waiting capacity is bounded, not overall
HTTP connection count. This is still a loopback demonstration, not an
internet-facing deployment.

## Install

From the project root, after committing Phase 9B:

    unzip -n ~/Downloads/RecommendIQ_phase9c.zip
    uv run ruff check --fix api/queued.py scripts/benchmark_queued_container.py tests/test_queued_api.py tests/test_queue_benchmark.py
    uv run ruff format api/queued.py scripts/benchmark_queued_container.py tests/test_queued_api.py tests/test_queue_benchmark.py
    uv run ruff check .
    uv run python -m pytest tests/test_queued_api.py tests/test_queue_benchmark.py -q
    uv run python -m pytest tests/ -q

14 new tests, expected 594 repository tests if the Phase 9B total is 580.
The packager ran the 14 new synthetic tests and the pre-existing isolated
API/smoke and load tests. Actual DuckDB/XGBoost/Docker performance and Ruff
must be verified on the user's machine.

## Build the opt-in container

The command intentionally replaces the running loopback demo containers,
briefly interrupting service. The Phase 9A API image and benchmark report
are preserved. Keep the original dashboard image: build **only** the API.

    export RECOMMENDIQ_BUNDLE_SHA256=d744f09cc9d355e1a66e477167c1676d8f7ec1948f9c5c7bd0a115ee342096bc
    docker compose -f compose.recommendiq.yaml -f compose.queue.yaml build api
    docker compose -f compose.recommendiq.yaml -f compose.queue.yaml up -d --no-build --force-recreate --wait
    docker compose -f compose.recommendiq.yaml -f compose.queue.yaml ps

Keep the same API key setting (if enabled). The dashboard remains on port
18501, API on 18000. Close the dashboard browser tab or refrain from
interacting with it until the benchmark finishes. Do not perform any
recommendation requests before benchmarking: the script requires clean
admission counters. GET /health/ready, /v1/model and /v1/admission do not
run inference. Use the API key header for protected endpoints if configured.

## Evaluate

    uv run python -m scripts.benchmark_queued_container

The script verifies the preserved Phase 9A/9B evidence chain, current
container isolation, different API image, same dashboard image, identical
Linux architecture, and one-worker command. It uses the same 16 frozen
reference users, 200 recommendations, 3 repetitions, deterministic request
ordering, concurrency levels 1/2/4/8/16 and 64 attempts per trial as Phase 9B.
It checks each success against the same sealed, label-free reference.
It also runs the same warm-up, readiness probes and recovery queries.
No validation/test labels or training parquet are used by serving.

Predeclared local experiment gates:
- 100% success at concurrency 1, 2, 4 and 8.
- At least one standardized 503 at concurrency 16.
- No unexpected response or health failures; at least one success per level.
- Queue reaches but never exceeds seven waiting requests.
- Warm-up and recovery succeed on every reference user.
- Started/completed/rejected server counters reconcile with measured outcomes,
  including warm-up and recovery; no cancelled waiting request.

The report separates successful latency, busy latency, accepted throughput,
success rate, and queue-full/timeout counters, and records comparison against
the previous benchmark. It saves reports/models/container_queue_benchmark.json
and refuses to overwrite it. The gates are engineering criteria for this
finite local workload, not latency SLOs or proof of an overall capacity
increase. A queue can trade increased successful delivery for higher p95
latency. The two runs occurred separately and may be affected by local
load. If the experiment fails, keep the failed evidence; don't silently tune.

## Commit after review

    git add api/queued.py compose.queue.yaml scripts/benchmark_queued_container.py tests/test_queued_api.py tests/test_queue_benchmark.py PHASE9C.md
    git add -f reports/models/container_queue_benchmark.json
    git commit -m "Evaluate bounded FIFO inference admission under synchronized bursts"
    git push origin main

To restore immediate rejection (recreates both services):

    docker compose -f compose.recommendiq.yaml up -d --no-build --force-recreate --wait

Do not rerun the original smoke/load benchmarks over their existing reports.
