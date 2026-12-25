# RecommendIQ — Phase 9B: Bounded local concurrency and load testing

Phase 9A passed Linux ARM64 container compatibility and exact parity on
3,200 recommendation candidates. The sequential container HTTP median
was 61.2409 ms, with a first request of 1127.0199 ms and p95 of 353.4794 ms.
Those 16 observations were not a load benchmark.

## Objective

Measure the unchanged single-worker API under synchronous request waves.
The server accepts at most one in-flight inference; overlapping valid
requests may receive standardized HTTP 503 plus Retry-After: 1. Accepted
responses must reproduce the frozen ranking. Rejecting excess work is
intentional backpressure, not evidence of capacity for every request.
No automatic retries, model changes, caching changes or extra API workers
are introduced in this phase.

The default benchmark consists of:

- 16 sequential warm-up requests, excluded from measured trials.
- Recommendation concurrency levels 1, 2, 4, 8, 16.
- 64 attempts per level per repetition, three repetitions (960 total).
- Each 64-attempt trial covers each of the 16 sealed reference users four
  times (8 warm and 8 cold users, randomized deterministically).
- Randomized order of concurrency levels within repetitions.
- One simultaneous readiness probe per synchronized request wave.
- 200 returned movies per successful request, identical benchmark payload
  size to the previous HTTP and container smoke tests.
- 16 sequential post-load recovery requests.

This is a finite synchronized-wave benchmark, not an open-loop offered-load
test nor a claim of production SLA, remote performance or maximum sustained
capacity. The warm-up cannot be described as a controlled cold-process
startup measurement: the running container may already have handled queries.

The report separates successful and rejected-request latency, accepted
and attempted requests per second, error classes, health latency, warm
and cold success counts, maximum final-score difference and recovery.
A high attempted throughput with many 503s is not high recommendation
throughput.

## Install and test

From the project root:

    unzip -n ~/Downloads/RecommendIQ_phase9b.zip
    uv run ruff check --fix scripts/load_container.py tests/test_container_load.py
    uv run ruff format scripts/load_container.py tests/test_container_load.py
    uv run ruff check .
    uv run python -m pytest tests/test_container_load.py -q
    uv run python -m pytest tests/ -q

Expected 9 new tests and 580 passing repository tests if unchanged.

## Run against the already-validated container deployment

Keep Docker Desktop and the Phase 9A containers running. Do not interact
with the dashboard or run any other load generator during measurement.
The host only sends requests to the already-validated local Compose
deployment. No public or arbitrary remote target is supported.

    export RECOMMENDIQ_BUNDLE_SHA256=d744f09cc9d355e1a66e477167c1676d8f7ec1948f9c5c7bd0a115ee342096bc
    docker compose -f compose.recommendiq.yaml ps
    uv run python -m scripts.load_container

If using optional API-key mode, set RECOMMENDIQ_API_KEY in this terminal
without revealing its value. The script checks existing artifact/report
hashes and exact container image identities before running.

The default 960 attempts are bounded. A smaller diagnostic run can use
--requests-per-trial 32 --repetitions 1, but it will generate the same
protected report path; use the default for the intended evidence.

The accepted criteria are:

- Every trial has at least one correct successful recommendation.
- Every non-successful recommendation response is a verified busy 503.
- Sequential trials have no busy rejections.
- At least one concurrent trial exercises backpressure.
- Every readiness probe passes.
- All 16 post-load recovery requests reproduce frozen results.
- All successful candidate ordering and final scores match the oracle.

No latency SLO threshold is assumed without prior workload evidence.

The script saves reports/models/container_load_benchmark.json, refuses
to overwrite it, and exits nonzero on a failed acceptance gate. Existing
validation/test interactions are never read; the oracle uses the sealed
label-free validation candidate score shards. Scores are not modified
and the comparison tolerance is unchanged.

## Commit after successful load test

    git add scripts/load_container.py tests/test_container_load.py PHASE9B.md
    git add -f reports/models/container_load_benchmark.json
    git commit -m "Benchmark bounded container inference concurrency and overload recovery"
    git push origin main

## Verification performed during packaging

All 9 isolated tests passed against synthetic httpx responses, including
synchronized request waves, success parity, standard backpressure,
unexpected failures and separate latency statistics. The actual model
bundle and Docker engine are not present in this packaging environment.
The real concurrency result and Ruff checks must be verified locally.
