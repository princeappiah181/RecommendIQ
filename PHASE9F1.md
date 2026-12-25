# Phase 9F.1 — Frozen serving candidate drift reference

Phase 9E passed all 12 operational observability gates. Phase 9F.1 establishes
the separate distribution-monitoring contract, without modifying running
containers, retraining models, reopening test data or accessing outcome labels.

## Reference and scope

The input is the **already sealed, label-free** 10% validation candidate
feature artifact plus its previously scored candidate artifact. It contains
2,308 query users and 461,600 rows (200 candidates per user). The script checks
the corresponding report/manifest pairs and Parquet content digests, verifies
the existing Phase 9E evidence and supplied frozen bundle manifest pin, matches
feature, retrieval, factor and ranker provenance, rejects unexpected (including
target) columns, and aligns both views by user/movie/timestamp/retrieval rank.
The serving bundle payload is not opened or deserialized.

All 64 model predictors and the deployed XGBoost ranker's **raw score** are
monitored. The historical score artifact also contains an alternative fusion
score; it is not the deployed retrieval-aware policy and is deliberately not
used. Per-user rank percentiles have a mechanically fixed marginal
distribution at a fixed budget, so their marginal PSI would not meaningfully
detect ranking-score drift.

A deterministic 50/50 user split, seed 42, stratifies by the existing
`user_is_cold` predictor. All candidate rows for one user stay together.
The reference and held-aside replay therefore have disjoint user IDs. This is
a historical serving-style reference, not an independent model-selection set
or a production population. No identifiers, candidate-level records, or
user histories are exported in the monitoring JSON reports. Per-feature
aggregate distributions are candidate-row weighted; the verified 200-row
budget gives every user the same total weight.

## Distribution monitoring

Each predictor/score gets a baseline histogram for all users, warm users,
and cold users (65 x 3 = 195 distributions). Low-cardinality inputs use exact
numerical categories and a previously unseen category bin. Other inputs
use up to nine distinct interior quantile cutpoints, plus explicit
underflow and overflow bins. Tied quantiles are deduplicated. Nonfinite
and null values cause input validation to fail.

Population Stability Index (PSI):

    PSI = sum((q_i - p_i) * log(q_i / p_i))

where p and q are normalized bin proportions with 1e-6 additive probability
smoothing and renormalization. PSI is zero for identical proportions; large
values indicate changed distributions. The provisional heuristic bands are
stable < 0.10, warning >= 0.10, alert >= 0.25. They are not formal significance
tests, calibrated false-positive guarantees, or evidence of performance
degradation. Correlated candidate rows and multiple monitored features require
care in interpretation. At least 30 distinct users must be present in a
cohort to compare it. The reference includes histogram edges, counts and
observed ranges; monitor output also reports previously unseen category and
out-of-reference-range fractions. A missing cohort is marked insufficient
rather than reported stable.

## Smoke acceptance

- Verify identity replay produces zero PSI across all distributions.
- Compare held-aside users and report all warnings, without requiring no drift.
- Replay only cold users to exercise composition drift. Detect the change in
  the all-user cold flag, report missing warm cohort, and show that the cold
  cohort's results did not change.
- Inject values above the observed range for movie_mean_rating and ranker_score
  in memory only. Confirm detection for all available cohorts.
- Preserve candidate counts, disjointness, provenance and no-overwrite output.

The injected shifts are detector checks, not predictions or actual observed
traffic. This phase does NOT add real-time drift collection, alert delivery,
model performance/label monitoring, a public user-feedback pipeline,
adaptation or retraining. Those require subsequent integration and real
traffic/outcomes. A passed smoke demonstrates detector behavior only.

## Run

From the repository root; complete and commit Phase 9E first.

    uv run ruff check --fix src/monitoring/drift.py tests/test_drift.py
    uv run ruff format src/monitoring/drift.py tests/test_drift.py
    uv run ruff check .
    uv run python -m pytest tests/test_drift.py -q
    uv run python -m pytest tests/ -q

16 new focused tests passed in the packaging environment via unittest.
A separate synthetic 124-user, 24,800-row end-to-end run passed all ten gates,
including report digest and overwrite protection. Ruff and the entire
repository suite were not available there. Actual frozen project inputs
have not been accessed by the packaging environment.

    export RECOMMENDIQ_BUNDLE_SHA256=d744f09cc9d355e1a66e477167c1676d8f7ec1948f9c5c7bd0a115ee342096bc
    uv run python -m src.monitoring.drift

Expected 2,308 users, 461,600 candidate rows, 65 monitored inputs and 1,154
reference / 1,154 holdout users (depending on cohort parity). The program
prints per-cohort stable/warning/alert counts and ten detector acceptance
checks. It publishes a new directory atomically:

    reports/monitoring/drift_baseline_v1/reference.json
    reports/monitoring/drift_baseline_v1/smoke.json

The report records the reference hash. Existing output is never intentionally
overwritten. If a test fails, retain the reports and investigate rather than
tuning detector thresholds until the smoke passes.

## Commit once checks pass

    git add src/monitoring/drift.py tests/test_drift.py PHASE9F1.md
    git add -f reports/monitoring/drift_baseline_v1/reference.json reports/monitoring/drift_baseline_v1/smoke.json
    git commit -m "Establish cohort-stratified label-free candidate drift monitoring baseline"
    git push origin main

Next planned phase: instrument aggregate serving feature/score windows and
compare them with the versioned reference, after reviewing cohort support and
the held-aside warning rates. Expose bounded metrics for Grafana only after
the online aggregation and scoring-parity checks pass.
