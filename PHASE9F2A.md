# Phase 9F.2A — Precision-aligned reference and local live drift observer

## Why this phase is separate

Phase 9F.1 passed its ten acceptance checks. Its holdout had four warm-cohort
warnings: user_days_since_last_rating (0.182671), user_min_rating (0.176819),
user_rating_count (0.162765), and user_positive_ratio (0.134386). The pooled and
cold cohorts had no warnings or alerts. Keep the existing heuristic PSI
thresholds (warning >= 0.10, alert >= 0.25) and the pooled, warm and cold views.
This is historical replay evidence, not detected production drift.

The offline feature export retains numeric types including float64, whereas
the serving ranker receives a float32 predictor matrix. Comparing values
from different representations can introduce artificial bin changes. This
phase fits a distinct float32 reference using exactly the same sealed,
label-free validation exports and deterministic cohort-stratified reference
split. The raw ranker score remains represented as float64 for histogram
evaluation. The original baseline and smoke report are preserved.

## Observer contract

- Tap the existing ranker's single predict call; pass through its exact score
  object. No second model prediction, feature query, model fit, or ranking
  policy change. The adapter is tied to the current portable engine's
  serialized, reentrant-lock contract; do not install it in an incompatible
  engine or share the underlying engine outside the adapter in production.
- Aggregate all 64 float32 predictors and the raw ranker score before top-k
  truncation, on successfully completed full-budget (200 candidates) requests.
- A process-local, 15-minute tumbling window starts at observer construction.
  Keep up to 2,048 distinct eligible users, first successful observation per
  user. All eligible candidates have equal weight; pooled and matching cohort
  histograms update together. No PSI until a cohort has 30 observed users.
- Deduplication uses ephemeral keyed hashes, with fresh keys on rotation.
  User tokens and keys remain in memory only and are not returned in metric
  snapshots. No raw IDs, candidate rows, model scores or histories are retained
  by the observer. Existing serving engine data handling is unchanged.
- Count duplicates, over-capacity, incomplete candidate pools, requests
  crossing a window boundary, and telemetry capture errors separately.
  These cases do not update histograms. Failed engine calls do not commit.
  Telemetry capture errors fail open instead of intentionally failing requests.
- Distinct-user admission and sample minimums mitigate repeat-user distortion
  but the first-arrival cap is not random sampling. A cohort can remain
  insufficient. Thresholds are heuristic, not hypothesis tests. The reference
  is historical; changes in user mix, catalog, data collection and feature
  generation must be diagnosed before considering retraining.
- This is a prerequisite, **not yet deployed API instrumentation**. No existing
  API, Docker, Prometheus or Grafana files are changed. Phase 9F.2B will add
  pinned startup loading, fixed-cardinality live metrics and dashboard panels
  once the actual frozen local engine passes replay and overhead is reviewed.
  The next phase must address scrape cadence and idle/expired windows.

## Run locally, from the project root

Prerequisites: completed Phase 9F.1, frozen portable bundle, and the original
10% candidate and ranked-candidate exports with their reports. Do not rebuild
the bundle or open the test partition. No new packages required. Existing
containers can remain up; avoid other active inference load during timing.

    uv run ruff format src/monitoring/live_drift.py scripts/validate_live_drift.py tests/test_live_drift.py
    uv run ruff check --fix src/monitoring/live_drift.py scripts/validate_live_drift.py tests/test_live_drift.py
    uv run ruff check .
    uv run python -m pytest tests/test_live_drift.py -q
    uv run python -m pytest tests/ -q

The new file has 18 tests (expected total: 647 if starting from 629).
The isolated tests passed in the preparation environment. A synthetic paired
replay also exercised histogram/reference publication, score policy input
validation and exact direct/observed response parity. Neither substitutes for
running the actual frozen model, Ruff and full suite on the Mac.

    export RECOMMENDIQ_BUNDLE_SHA256=d744f09cc9d355e1a66e477167c1676d8f7ec1948f9c5c7bd0a115ee342096bc
    uv run python -m scripts.validate_live_drift --build-reference
    uv run python -m scripts.validate_live_drift --smoke

The reference stage preserves the v1 files and verifies provenance, uses
1,153 reference and 1,155 held-aside users and reports holdout status counts.
These counts need not match v1 exactly and are not pass/fail gates. The smoke
uses 32 warm + 32 cold held-aside users, 12,800 candidates, runs paired direct
(inactive tap) and instrumented queries, alternates their order and verifies
every candidate against sealed label-free scores. It also requires exact
direct versus instrumented response equality excluding elapsed time,
checks four additional duplicate top-k requests, validates all per-histogram
totals and compares cohort PSI values with offline replay. Engineering
reproduction tolerance: 0.02 absolute PSI, not a detector threshold.
The nine smoke acceptance checks should be true, with no capture errors.

Latency report is 64 paired local sequential queries per condition, excluding
startup, with four direct warm-up calls. It is not HTTP/load performance.
No latency hard gate is assumed; inspect the measured overhead before
introducing monitoring into the API.

Outputs:
    reports/monitoring/drift_serving_v2/reference.json
    reports/monitoring/drift_serving_v2/reference_audit.json
    reports/monitoring/drift_serving_v2/local_live_smoke.json

Existing output is protected from replacement. If a stage fails, retain its
evidence and investigate before creating a replacement. No test outcomes or
validation labels are accessed. Do not adjust thresholds to force a pass.

## Commit only after local validation

    git add src/monitoring/live_drift.py scripts/validate_live_drift.py tests/test_live_drift.py PHASE9F2A.md
    git add -f reports/monitoring/drift_serving_v2/reference.json
    git add -f reports/monitoring/drift_serving_v2/reference_audit.json
    git add -f reports/monitoring/drift_serving_v2/local_live_smoke.json
    git diff --cached --stat
    git commit -m "Validate precision-aligned drift reference and bounded live inference observer"
    git push origin main
