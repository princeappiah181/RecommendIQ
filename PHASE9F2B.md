# RecommendIQ — Phase 9F.2B: deployed candidate drift observability

Phase 9F.2A passed the four reference gates and nine local observer gates:
64 held-aside historical query users, 12,800 candidates, exact direct versus
instrumented recommendation parity, and zero PSI difference across all three
cohorts. Median local inference was 58.9983 ms without and 59.7562 ms with
observation (0.7579 ms, 1.28% relative median overhead). This was a sequential
paired replay, not a concurrent HTTP benchmark. The balanced 32/32 sample
produced heuristic alerts in warm and pooled distributions; it does not
establish production drift or accuracy degradation.

## Scope and contract

This additive package preserves the pinned frozen model, the Phase 9F.2A
observer and reference, all existing HTTP routes, bounded FIFO admission,
API-key policy and Phase 9D operational metrics. It installs a new opt-in
single-worker API entry point, read-only reference mount, additional rule
group, and a separate provisioned twelve-panel Grafana dashboard. No original
Compose, Prometheus, Grafana or application files are overwritten. In
particular, retain the corrected Phase 9E secret-file configuration from
your Mac. The new reference hash must be pinned in the environment; startup
fails if the file, bundle provenance, predictor list or histogram inventory
differs. No fallback to an unverified reference.

The observer records the first complete successful 200-candidate inference
for each distinct user within a process-local 900-second window. It has a
2,048-user cap; a cohort needs at least 30 distinct users. A successful worker
completion, not necessarily a client receiving an HTTP body, counts as one
eligible observation. The input is the actual ranker float32 matrix and the
raw ranker score. No new model predictions, refits, test labels, raw per-user
records, hashes of user identifiers, or histogram-bin details are exposed as
metrics. Phase 9F.2A's ephemeral keyed deduplication tokens remain internal.

The existing authenticated /metrics endpoint now exports:
- drift_snapshot_ok (0 only if drift snapshot rendering fails; existing
  operational telemetry remains available); window generation, age and size;
  maximum users, minimum cohort users and thresholds.
- drift_cohort_users, drift_candidate_rows, drift_cohort_ready (0/1).
- drift_psi{cohort,distribution} and drift_status_count{cohort,status}
  **only for ready cohorts**. Expired or insufficient cohorts omit PSI rather
  than report zero. Prometheus marks omitted series stale after a scrape.
- drift_observations_total{outcome} process-lifetime counters for observed,
  duplicate, capacity, partial, boundary and capture_error.

All metric names have the recommendiq_ prefix. There are at most 227 new
samples at a successful full scrape (195 PSI, 9 status counts, 9 cohort
inventory, 8 scalars, 6 outcome counters). No label is derived from request
IDs, user IDs, movie IDs, tokens, timestamps or digests.

The additional Prometheus configuration preserves the original four
operational rules, the existing scrape token path and pinned observer
images. It adds three warnings: snapshot failure for 1 minute, capture
errors for 1 minute, and a heuristic alert-level PSI count in a ready cohort
for 2 minutes. The cohort rule requires a healthy target and snapshot,
window age at least 2 minutes, and sufficient observations. Thus the age gate
breaks pending alerts on window rotation even if users arrive quickly; the
earliest sustained cohort shift warning is after about four minutes in a new
window. These time controls are operational choices, not calibrated
statistical tests. Thresholds remain 0.10/0.25; all drift alerts are for
investigation only. No notification receiver, production SLO or automatic
retraining is configured. Keep all services local/loopback.

## 1. Install and validate isolated tests

First ensure Phase 9F.2A code and its three validated reports are committed.
Use the same project root and environment.

    cd ~/Projects/RecommendIQ
    unzip -n ~/Downloads/RecommendIQ_phase9f2b.zip
    uv run ruff format api/drift_monitored.py scripts/smoke_live_drift.py tests/test_drift_monitored.py
    uv run ruff check --fix api/drift_monitored.py scripts/smoke_live_drift.py tests/test_drift_monitored.py
    uv run ruff check .
    uv run python -m pytest tests/test_drift_monitored.py -q
    uv run python -m pytest tests/ -q

Expected 14 new tests, 661 total if Phase 9F.2A had 647. The preparation
environment passed the 14 synthetic new tests and 35 existing selected
monitor/queue/observer tests. YAML and JSON were parsed, and all 12 panel
positions checked for overlap. Ruff, Docker/Compose, promtool, actual
Prometheus/Grafana and the full repository suite were not available here.
The actual deployment and visual rendering must be verified on your Mac.

## 2. Set trusted pins and retain existing credentials

    export RECOMMENDIQ_BUNDLE_SHA256=d744f09cc9d355e1a66e477167c1676d8f7ec1948f9c5c7bd0a115ee342096bc
    export RECOMMENDIQ_DRIFT_REFERENCE_SHA256=cde4966e40564abffd7f56868dd225522e3b2019c82fb479b22c29de538b8696

If running in a new terminal, restore the SAME Phase 9E environment (API
key, metrics token/secret file and Grafana credential/file variables, as
applicable). Do not generate a new Grafana password; use its existing
persistent-volume password. If RECOMMENDIQ_GRAFANA_PASSWORD is not set in
the shell, read it securely for smoke authentication:

    printf 'Existing Grafana admin password: '
    read -s RECOMMENDIQ_GRAFANA_PASSWORD
    printf '\n'
    export RECOMMENDIQ_GRAFANA_PASSWORD

Never paste credentials into chat, a Git commit, shell command literal or
diagnostic report. Keep your working corrected compose.observability.yaml.

Use an array of arguments in zsh/bash to avoid repeating all four overlays:

    dc=(docker compose -f compose.recommendiq.yaml -f compose.monitoring.yaml -f compose.observability.yaml -f compose.drift.yaml)

Use the same terminal for the rest of the phase.

## 3. Configuration and synthetic Prometheus rule checks

    "${dc[@]}" run --rm --no-deps --entrypoint /bin/promtool prometheus check config /etc/recommendiq-drift/prometheus.yml
    "${dc[@]}" run --rm --no-deps --entrypoint /bin/promtool prometheus test rules /etc/recommendiq-drift/alerts_test.yml

Expect seven alert rules (four existing and three new), and six synthetic
alert evaluation scenarios. The latter check sustained shift timing, sample
sufficiency, snapshot failure, window rotation and capture errors. Do not
start the new API if preflight fails.

## 4. Build and start all four services

Close any active recommendation clients and avoid other recommendation load
for the duration of smoke; Grafana/Prometheus scrapes and healthchecks are
fine. Recreate containers without deleting volumes. API is intentionally
restarted to start with a fresh observation window.

    "${dc[@]}" build api
    "${dc[@]}" up -d --no-build --force-recreate --wait
    "${dc[@]}" ps

The Streamlit image remains phase9a. The API image is phase9f2b. No
observer image rebuild, model retraining or serving-bundle rebuild.

## 5. Actual HTTP, Prometheus and Grafana parity

Run immediately after startup so the observer is pristine.

    uv run python -m scripts.smoke_live_drift

The script checks the pinned, read-only artifact mount, existing port/user/
network isolation, exact provisioned dashboard, Prometheus target and local
Phase 9F.2A evidence. It derives the same 64 sealed reference queries, runs
64 full-budget sequential HTTP requests, four repeated top-10 requests
and eight concurrent full-budget repeated requests. It checks full ranking
parity and prefix parity, cohort counts, PSI against independent offline
histograms, all drift outcomes and queue/HTTP counts, single-target
Prometheus and Grafana-proxy equality, and both alert groups' health.
No test interactions/labels are read.

Expected 64 unique observations, 12 duplicate observations, 12,800 monitored
candidate rows, 195 PSI gauges, 227 new samples at full readiness, 76
successful HTTP queries, 12 acceptance checks. The drift counts should be
consistent with the local smoke; do not tune thresholds to force all stable.
Unrelated recommendation traffic or rotation invalidates this experiment.
An 8-request concurrent duplicate burst tests integration within the existing
queue capacity; it is not a sustained comparative load benchmark. Its
latency is reported separately. Rule health does not require rules to fire in
this short run; promtool tests exercise synthetic firing and suppression.

Report:
    reports/monitoring/drift_serving_v2/http_observability_smoke.json

Existing evidence is protected against overwrites. Setup/HTTP failures may
stop before report publication; diagnose and restart with a fresh window.
No test labels or user-level recommendation rows are written to the report.

## 6. Inspect actual Grafana

- Existing dashboard: http://127.0.0.1:13000/d/recommendiq-serving/
- New dashboard: http://127.0.0.1:13000/d/recommendiq-drift/
- Prometheus target: http://127.0.0.1:19090/targets
- Prometheus alerts: http://127.0.0.1:19090/alerts

Open the new dashboard soon after smoke while the window remains ready.
Once the 15-minute window expires, the readiness gauges become 0 and current
PSI disappears until new observations accumulate. Historical time series can
still show prior windows. Inspect the top PSI inputs with cohort sample
sizes rather than interpreting PSI as a performance or fairness metric.

## 7. Commit after successful validation

    git add PHASE9F2B.md api/drift_monitored.py compose.drift.yaml scripts/smoke_live_drift.py tests/test_drift_monitored.py deploy/observability/drift deploy/observability/grafana/dashboards/drift.json
    git add -f reports/monitoring/drift_serving_v2/http_observability_smoke.json
    git diff --cached --stat
    git commit -m "Deploy bounded candidate drift monitoring with Prometheus and Grafana"
    git push origin main

To roll back serving instrumentation without deleting data/state, recreate
the earlier API/dashboard/observer configuration using only the base,
monitoring and observability Compose files (no compose.drift.yaml). The
new provisioned Grafana dashboard file may remain visible but has no live
drift series until the drift API is re-enabled. No down -v.
