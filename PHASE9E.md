# RecommendIQ — Phase 9E: Prometheus and Grafana

Phase 9D passed 10/10 acceptance gates. Its 64-request smoke produced 56
successful recommendations, eight intentional queue-full 503 responses,
one separately tested invalid request, no internal errors, no missed
readiness probes, and 200 exported metric samples. This phase connects the
existing monitored API to a local time-series collector and provisioned
operational dashboard, without rebuilding the API or its dashboard image.

## Architecture

The base Compose file and Phase 9D overlay remain in use. A third overlay,
compose.observability.yaml, adds:

- Prometheus v3.13.7 (LTS) at http://127.0.0.1:19090
- Grafana OSS 13.4.1 (Ubuntu image) at http://127.0.0.1:13000
- A single scrape job on the default Compose network, target
  http://api:8000/metrics, 5-second scrape interval, 3-second timeout
- A provisioned Prometheus data source and ten-panel serving dashboard
- Four provisional local alert rules (target unavailable, internal errors,
  queue deadline exceeded, elevated busy fraction with minimum traffic)
- Named persistent volumes for time-series and dashboard state;
  Prometheus retention flags specify seven days and 512 MB for blocks.
  This is not a strict overall volume size limit (WAL/head also use space).

The containers have read-only root filesystems, dropped capabilities,
non-root users and loopback-only published ports. The observers do not mount
the bundle, training data, or reports. Credentials are supplied through
environment-sourced Compose secrets, not committed configuration values.
The Prometheus UI is unauthenticated and is intended only for local use.
Do not expose these services to the internet without a separately reviewed
TLS/authentication/networking configuration. Local Docker users are trusted.

Sources for the pinned versions and configuration:
- https://prometheus.io/download/
- https://prometheus.io/docs/prometheus/latest/configuration/configuration/
- https://prometheus.io/docs/prometheus/latest/installation/
- https://grafana.com/grafana/download/13.4.1?edition=oss&platform=docker
- https://grafana.com/docs/grafana/latest/setup-grafana/configure-docker/
- https://grafana.com/docs/grafana/latest/administration/provisioning/
- https://docs.docker.com/reference/compose-file/secrets/

Grafana legacy HTTP APIs are supported for this pinned version but
deprecated in Grafana 13; the smoke uses them for dashboard/data source
verification. Recheck these endpoints if upgrading Grafana. Image tags
are version pinned, not digest pinned; the smoke records actual image IDs.

## Step 1 — Install and test

After committing Phase 9D:

    cd ~/Projects/RecommendIQ
    unzip -n ~/Downloads/RecommendIQ_phase9e.zip
    uv run ruff check --fix scripts/smoke_observability.py tests/test_observability.py
    uv run ruff format scripts/smoke_observability.py tests/test_observability.py
    uv run ruff check .
    uv run python -m pytest tests/test_observability.py -q
    uv run python -m pytest tests/ -q

Expected ten new isolated tests and 613 tests total if Phase 9D contained
603. All ten new tests passed in the packaging environment, using static
configuration and synthetic HTTP responses. Docker, promtool, real
Prometheus/Grafana HTTP behavior, visual rendering, Ruff and the entire
repository test suite were not available in that environment.

## Step 2 — Set credentials in the same terminal

Keep RECOMMENDIQ_API_KEY unchanged if the existing API was started with key
authentication. In the default no-key local mode, a dummy scrape header
is harmless. Do not change the running API key without recreating the
service and revalidating it.

    export RECOMMENDIQ_BUNDLE_SHA256=d744f09cc9d355e1a66e477167c1676d8f7ec1948f9c5c7bd0a115ee342096bc
    export RECOMMENDIQ_METRICS_TOKEN="${RECOMMENDIQ_API_KEY:-local-development-monitoring}"
    printf 'Choose Grafana admin password (at least 16 characters): '
    read -s RECOMMENDIQ_GRAFANA_PASSWORD
    printf '\n'
    export RECOMMENDIQ_GRAFANA_PASSWORD

Remember this password for Grafana login. The first startup initializes the
admin password in Grafana's persistent volume. If restarting later, enter
the existing password rather than a newly chosen one: setting the secret
does not reset an initialized Grafana database. Never paste the password
into chat or commit it to Git. Use the same shell for the smoke test.

## Step 3 — Pull images, validate rules, start only the observers

Keep the Phase 9D API and Streamlit dashboard healthy/running.
The commands use the original project name and are intentionally targeted
at the two new services, without recreating the previous services.

    docker compose -f compose.recommendiq.yaml -f compose.monitoring.yaml -f compose.observability.yaml pull prometheus grafana

    docker compose -f compose.recommendiq.yaml -f compose.monitoring.yaml -f compose.observability.yaml run --rm --no-deps --entrypoint /bin/promtool prometheus check config /etc/prometheus/prometheus.yml

    docker compose -f compose.recommendiq.yaml -f compose.monitoring.yaml -f compose.observability.yaml up -d --no-build --no-recreate prometheus grafana

    docker compose -f compose.recommendiq.yaml -f compose.monitoring.yaml -f compose.observability.yaml ps

The new observers do not have in-container healthcheck commands; Compose
reports them running and the host smoke checks actual API readiness and
queries. Give Grafana time to initialize. If the preflight fails, do not
ignore the error. Share the error output without credentials.

## Step 4 — Live end-to-end smoke

Do not use any recommendation clients, the Streamlit dashboard, or other
load generators during this test.

    uv run python -m scripts.smoke_observability

The smoke checks the original API/dashboard container image identity,
observer isolation/versions, the selected monitoring evidence chain,
Prometheus target health and the provisioned Grafana data-source/dashboard.
It then runs 48 frozen-reference recommendation attempts: 16 in waves of
eight, 16 in a wave of sixteen, and 16 sequential recovery, plus one invalid
request. Existing reference features and scores are checked, not labels.

It waits for Prometheus to scrape exactly the direct API counters, verifies
Grafana can query the same data through its authenticated datasource proxy,
checks the provisioned panel queries and all four rules are evaluated
without error, and reconciles HTTP, inference and queue counters. Prometheus
scrapes asynchronous snapshots, so waiting for collection is intentional.
Expected typical outcomes: 40 successes and eight busy responses, but the
actual overload mix may differ while preserving acceptance rules.

The report is reports/models/observability_smoke.json. Preserves prior
reports and refuses overwrites. On unmet acceptance criteria it returns a
nonzero exit status. Setup failures such as missing credentials, unhealthy
targets or scrape timeout may abort before publishing a report.

## Step 5 — Inspect the live interfaces

- Prometheus targets: http://127.0.0.1:19090/targets
- Prometheus alerts: http://127.0.0.1:19090/alerts
- Grafana: http://127.0.0.1:13000 (user admin, your chosen password)
- Direct dashboard link after login:
  http://127.0.0.1:13000/d/recommendiq-serving/

Use Grafana's last 15 minutes range. Rate/percentile panels are blank
before sufficient scrapes or when there are no observations; this is not
a service failure. The smoke has deliberately generated traffic; inspect
soon after it completes.

Dashboard panels show scrape health, worker activity, queue occupancy,
completed inference count, throughput by HTTP status, p95 histogram
estimates, queue saturation, rejection reasons, inference success fraction
and readiness/invalid requests. P95 estimates are approximate histogram
quantiles over one minute, and brief queue peaks may fall between scrapes.
The peak occupancy gauge preserves the maximum since process startup.

Prometheus rules evaluate locally. No alert receiver, notification channel,
remote access or production alert thresholds are configured. This phase
is application operational observability rather than model drift, accuracy,
bias, data freshness or online outcome monitoring.

## Step 6 — Commit after review

    git add compose.observability.yaml deploy/observability scripts/smoke_observability.py tests/test_observability.py PHASE9E.md
    git add -f reports/models/observability_smoke.json
    git commit -m "Integrate Prometheus and provision Grafana serving observability"
    git push origin main

To stop only the two observer services, with the same environment:

    docker compose -f compose.recommendiq.yaml -f compose.monitoring.yaml -f compose.observability.yaml stop grafana prometheus

The selected API/dashboard continue running and named volumes are retained.
Do not use `down -v` unless intentionally deleting persistent monitoring
data and Grafana state.

- Credentials are stored privately in ~/.recommendiq/observability-secrets/.
- Docker uses file-based secrets instead of environment-sourced secrets.
- Both monitoring containers retain their read-only filesystem protection.
- All 12 live acceptance checks passed.
