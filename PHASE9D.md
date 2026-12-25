# RecommendIQ — Phase 9D: Serving instrumentation and monitoring smoke

## Entry condition

Phase 9C passed every gate. Across 960 measured attempts, bounded FIFO
increased successful responses from 372 to 864 (38.75% to 90.00%),
reduced expected busy responses from 588 to 96 (83.67% reduction), and
had zero queue timeouts. Successful responses at concurrency eight were
100%, with p95 HTTP latency 491.9315 ms. This is a finite local burst test,
not a sustained-throughput benchmark or production SLO.

Phase 9D retains one inference worker, seven waiting requests, a
one-second wait deadline, the immutable bundle, and both original
container configurations. The optional monitored entry point adds metrics
without modifying the previously verified serving or queue modules.
No package dependencies, extra workers, or training data are added.

## Instrumentation

GET /metrics returns Prometheus text exposition format 0.0.4, implemented
using the Python standard library (see
https://prometheus.io/docs/instrumenting/exposition_formats/).
The existing optional API-key authorization applies. In unauthenticated
development mode, metrics are available only through the same loopback
deployment as the API.

Metrics include:

- HTTP counter and latency histogram keyed by fixed route group and fixed
  response status category. Unknown paths are grouped as "other"; a handler
  not reaching final ASGI response-body dispatch is "aborted". Scrapes
  themselves are excluded. No user ID, title, raw path, input, key, or
  request identifier appears in a label or metric.
- Queue waiting duration for **admitted** requests, including immediately
  admitted requests; queue-timeout/full counters are distinct.
- Worker duration from admission until future completion, with outcome
  ok/error/cancelled. This is wall time, not CPU time or remote HTTP latency.
- Current pending and active gauges, capacities, peak pending, cumulative
  started/completed, rejected/cancelled counters and process uptime.

The fixed histogram bounds are 5/10/25/50/75/100/200/300/500/1000/2000/5000 ms.
The metrics store aggregate counts/sums, not per-request histories.
Metrics are process-local and reset when the service restarts. Scrapes do
not measure the network or persisted application state. The same existing
structured request logs remain available.

## Install

    cd ~/Projects/RecommendIQ
    unzip -n ~/Downloads/RecommendIQ_phase9d.zip
    uv run ruff check --fix api/monitored.py scripts/smoke_monitoring.py tests/test_monitored_api.py
    uv run ruff format api/monitored.py scripts/smoke_monitoring.py tests/test_monitored_api.py
    uv run ruff check .
    uv run python -m pytest tests/test_monitored_api.py -q
    uv run python -m pytest tests/ -q

Expected nine new tests, 603 total if the prior suite contained 594.
The packaging environment passed nine synthetic monitoring tests and
41 previous isolated API, smoke, load, and queue tests. It did not run
Ruff, Docker, full repository pytest or the real model bundle.

## Build and start

Keep the existing dashboard image. The following opt-in override briefly
interrupts both local services while recreating the API and its dashboard.

    export RECOMMENDIQ_BUNDLE_SHA256=d744f09cc9d355e1a66e477167c1676d8f7ec1948f9c5c7bd0a115ee342096bc
    docker compose -f compose.recommendiq.yaml -f compose.monitoring.yaml build api
    docker compose -f compose.recommendiq.yaml -f compose.monitoring.yaml up -d --no-build --force-recreate --wait
    docker compose -f compose.recommendiq.yaml -f compose.monitoring.yaml ps

The same loopback ports, non-root processes, read-only bundle and one
worker are retained. With API-key mode enabled, continue using the same
key environment setting; do not paste the secret into logs or chat.

## Smoke test

Do not interact with the dashboard or other recommendation clients
during the smoke. Health probes from Docker may occur normally.

    uv run python -m scripts.smoke_monitoring

It verifies the Phase 9C evidence chain and image/command isolation,
loads the identical sealed validation references, then sends 64 known
recommendation attempts: 16 sequential, 16 in waves of 8, 16 in a wave
of 16, and 16 sequential recovery. One invalid request is also sent.
Every successful response is checked against the frozen 200-candidate
oracle; no evaluation labels are opened. Status 503 must conform to the
original busy response. The script checks:

- all 16 requests succeed in the sequential, within-capacity and recovery
  groups; at concurrency 16, at least one success and one standard 503;
- no unexpected response or failed readiness probe;
- HTTP success, busy, validation and internal-error counters match
  observed outcomes; inference started/completed, queue rejection,
  cancellation and histogram counts reconcile;
- queue peak, capacity, deadline and worker limit remain correct and
  queue/worker are idle after completion;
- cumulative histograms have ordered bucket counts (including +Inf),
  consistent count and nonnegative increments;
- fixed bounded sample cardinality and monotonic uptime.

Latency means are exact aggregate interval means. P95 values in the
report's interval_latency_metrics are *upper bounds of the containing
histogram bucket*, not exact percentile measurements. If p95 is above
the largest finite bucket, that upper bound is null, with an overflow flag.
The per-phase client latency estimates are the actual finite sample
statistics; server and client latency boundaries differ.

The benchmark writes reports/models/monitoring_smoke.json and will not
overwrite previous evidence; on a false acceptance gate it exits nonzero.
Unexpected setup errors or invalid telemetry may stop it before writing.
Do not tune or delete a failed result merely to pass.

Afterward, inspect the metrics endpoint locally (only if no key is set):

    curl -fsS http://127.0.0.1:18000/metrics

With authentication enabled, use a header referencing the existing shell
environment variable, without printing it:

    curl -fsS -H "X-API-Key: ${RECOMMENDIQ_API_KEY}" http://127.0.0.1:18000/metrics

## Monitoring queries

See docs/monitoring_queries.md. This phase exports real metrics but does
not install Prometheus, Grafana, or alert notification delivery. Integration
with a time-series collector and dashboard is a separate deployment step.

## Commit

    git add api/monitored.py compose.monitoring.yaml scripts/smoke_monitoring.py tests/test_monitored_api.py docs/monitoring_queries.md PHASE9D.md
    git add -f reports/models/monitoring_smoke.json
    git commit -m "Instrument bounded FIFO serving and verify operational metrics"
    git push origin main

Restore the selected Phase 9C API if necessary:

    docker compose -f compose.recommendiq.yaml -f compose.queue.yaml up -d --no-build --force-recreate --wait
