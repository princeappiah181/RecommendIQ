# RecommendIQ metrics — proposed collector queries

The opt-in monitored API uses Prometheus text 0.0.4. These example PromQL
queries assume a future Prometheus scrape job for the API. They are not
prevalidated alert rules or actual production latency objectives. We have
not deployed the collector yet.

## Operational panels

Successful recommendation requests per second (five-minute window):

    sum(rate(recommendiq_http_requests_total{route="recommendations",status="200"}[5m]))

Busy recommendation responses per second:

    sum(rate(recommendiq_http_requests_total{route="recommendations",status="503"}[5m]))

Success ratio among accepted and busy inference requests only (exclude
malformed requests and unauthorized clients; undefined with zero traffic):

    sum(rate(recommendiq_http_requests_total{route="recommendations",status="200"}[5m]))
    /
    sum(rate(recommendiq_http_requests_total{route="recommendations",status=~"200|503"}[5m]))

Estimated p95 successful server HTTP duration (seconds):

    histogram_quantile(0.95,
      sum by (le) (rate(recommendiq_http_request_duration_seconds_bucket{route="recommendations",status="200"}[5m]))
    )

Estimated p95 admitted queue wait (seconds):

    histogram_quantile(0.95,
      sum by (le) (rate(recommendiq_queue_wait_seconds_bucket[5m]))
    )

Estimated p95 successful worker duration (seconds):

    histogram_quantile(0.95,
      sum by (le) (rate(recommendiq_worker_duration_seconds_bucket{outcome="ok"}[5m]))
    )

Current waiting requests and capacity:

    recommendiq_queue_pending
    recommendiq_queue_capacity

Rejection rate by reason:

    sum by (reason) (rate(recommendiq_queue_rejections_total[5m]))

Unexpected model/worker exceptions (distinct from overload):

    sum(rate(recommendiq_worker_duration_seconds_count{outcome="error"}[5m]))

## Investigation and alert candidates

- Collector target down: use the collector's `up` metric once available.
- Elevated 503 rate: distinguish queue saturation from queue deadline
  expiration, then correlate with successful response latency.
- Internal 500 responses: investigate sanitized structured logs with the
  response correlation ID.
- Pending at capacity: observe sustained saturation with both gauge and
  rejection rate. A brief burst is expected and not necessarily an outage.
- Queue timeout growth: may indicate degraded worker performance or
  excessive arrival rate.
- Latency: use a successful status-specific histogram, not a mixture of
  successes and fast rejection responses.

Choose sustained windows, minimum traffic requirements and thresholds
after observing a representative workload on the actual deployment.
Do not interpret the finite local Phase 9C p95 as a production SLA.
Sums of process-local counters across restarts must use rate/increase
over scraped time series rather than raw subtraction over arbitrary
process lifetimes.
