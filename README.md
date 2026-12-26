# RecommendIQ

![RecommendIQ System Architecture](docs/images/recommendiq-architecture.png)

**End-to-end personalized movie recommendations, learning to rank, and ML serving observability.**

RecommendIQ is a reproducible machine learning engineering project built on MovieLens 32M. It combines point-in-time feature engineering, collaborative candidate retrieval, retrieval-aware learning to rank, a portable inference engine, a FastAPI service, a Streamlit application, and Prometheus/Grafana monitoring.

**Author:** Prince Appiah, PhD in Data Science  
**Status:** Completed through Phase 9F.2B — locally deployed and validated. The selected recommendation policy is frozen.

| Scale and outcome | Measured result |
|---|---:|
| Historical rating interactions processed | 32,000,204 |
| Engineered predictors | 64 |
| Training-known serving catalog | 50,977 movies |
| Held-out catalog NDCG@10 | 0.24353 → **0.27663** (+13.6% relative) |
| Held-out catalog Recall@10 (known positives) | 0.05166 → **0.06043** (+17.0% relative) |
| Portable median local inference latency | 295.15 → **56.21 ms** (5.25× speedup) |
| Deployed drift monitoring | 65 distributions × 3 cohorts |

The results are from offline historical evaluation and local benchmarks, not online experiments or a public production service.

[Architecture](#architecture) · [Test results](#final-held-out-catalog-evaluation) · [Serving benchmarks](#serving-and-reliability-benchmarks) · [Monitoring](#monitoring-and-drift) · [Run locally](#run-locally)

![RecommendIQ Streamlit application showing personalized movie recommendations for a warm user](docs/images/recommendation-warm.png)

*The local application returns ranked movies, retrieval ranks, ranking scores, and request timing from the frozen recommendation service.*

## Architecture

```mermaid
flowchart TD
    subgraph OFF["Offline data and model development"]
        A["MovieLens 32M<br/>Ratings and movie metadata"] --> B["DuckDB ingestion, quality checks and EDA"]
        B --> C["Chronological train / validation / test split"]
        C --> D["Point-in-time features<br/>21 historical + 28 content + 15 affinity"]
        D --> E["Training-only catalog and sparse SVD"]
        D --> F["Regression, classification and learning-to-rank experiments"]
        E --> G["Validation-only retrieval selection"]
        F --> H["Validation-only reranking selection"]
        G --> I["Frozen recommendation policy"]
        H --> I
        I --> J["Held-out full-catalog evaluation<br/>Score first, evaluate observed outcomes second"]
        I --> K["Portable bundle<br/>DuckDB snapshots + NPZ factors + verified XGBoost ranker"]
        G --> V["Sealed label-free validation exports"]
        H --> V
        V --> R["Precision-aligned PSI reference"]
    end
    subgraph SERVE["Local Docker Compose serving stack"]
        U["Historical user ID / top-k"] --> S["Streamlit"]
        S --> API["FastAPI<br/>Bounded FIFO admission"]
        API --> T["Retrieve 200 candidates<br/>Warm-user RRF / cold-user popularity"]
        K --> T
        T --> X["Frozen 64-feature reconstruction<br/>XGBoost ranking"]
        K --> X
        X --> Y["75% retrieval percentile<br/>+ 25% ranker percentile"]
        Y --> API
        X --> O["Bounded feature / score drift observer"]
        R --> O
        API --> M["Operational and drift metrics"]
        O --> M
        M --> P["Prometheus<br/>7 alert rules"]
        P --> Q["Grafana<br/>Serving health and candidate drift"]
    end
```

### Design decisions

- **Temporal integrity:** training features use expanding historical windows and exclude the current interaction timestamp. Validation, test, and serving use frozen training snapshots; evaluation outcomes are not available to the scoring pipeline.
- **Two-stage recommendation:** train-only sparse SVD learns from 12,758,783 positive user–movie pairs (64 latent components). Weighted reciprocal rank fusion (RRF) combines SVD dot product, popularity, and SVD cosine rankings. Previously seen training movies are excluded. Users without usable collaborative history receive a popularity fallback.
- **Retrieval-aware ranking:** the final policy deliberately retains the retrieval signal. Each user receives up to 200 label-free candidates, with percentile-normalized scores blended as `0.75 × retrieval + 0.25 × XGBoost ranker`. Movie ID resolves ties deterministically.
- **Frozen serving artifact:** the bundle contains immutable training snapshots, catalog and SVD factors, the selected XGBoost ranker, and a provenance manifest. Runtime checks verify the trusted manifest, file digests, and compatible dependencies before loading. Serving does not need the original training Parquet or evaluation interactions.
- **Controlled concurrency:** a single inference worker admits one active request and up to seven FIFO waiting requests (one-second queue-wait limit). Overload is rejected explicitly with HTTP 503 rather than accumulating unbounded work.
- **Observability:** operational counters and latency histograms, feature/score distribution monitoring, cohort-aware PSI, seven local alert rules, and two provisioned Grafana dashboards.

## Data and experimentation

Dataset: [MovieLens 32M (GroupLens)](https://files.grouplens.org/datasets/movielens/ml-32m.zip), with 200,948 users and metadata for 87,585 movies. The serving catalog contains 50,977 movies known to the training data.

| Chronological partition | Interactions | Purpose |
|---|---:|---|
| Train | 25,600,164 | Feature history, model fitting, and catalog construction |
| Validation | 3,200,021 | Model and policy selection |
| Test | 3,200,019 | Frozen final catalog evaluation |
| **Total** | **32,000,204** | |

The full feature pipeline materialized 64 predictors across all three partitions in **381.25 seconds** (peak process memory 3,402.25 MiB) on the local Mac. It validated record conservation, unique interaction keys, point-in-time constraints, finite predictors, and target preservation. The six non-predictor columns are user ID, movie ID, timestamp, rating, liked, and relevance.

Experiments used deterministic user-based samples of the training and validation partitions. Statistical baselines, ridge/logistic regression, histogram gradient boosting, LightGBM, and XGBoost were compared.

**Selected validation results (10% user sample):**

| Task | Reference | Selected policy / result |
|---|---|---|
| Rating regression (RMSE ↓) | User–movie bias: 0.97917 | Warm-gated residual history + affinity: **0.97385** |
| Preference classification (ROC-AUC ↑; log loss ↓) | Direct XGBoost: 0.71719; 0.61478 | XGBoost with cold-user movie-rate fallback: **0.72052; 0.61233** |
| Candidate retrieval (known-positive macro Recall@200 ↑) | Popularity: 0.33016 | RRF dot/popularity/cosine: **0.36942** |
| Catalog reranking (known-positive macro NDCG@10 ↑) | Retrieval order: 0.28130 | Retrieval-aware XGBoost blend: **0.31784** |

The regression and classification branches are independent experiments, not components of the deployed ranker. Direct supervised reranking of retrieved movies performed worse than retrieval order on validation. Retaining the retrieval prior improved catalog ranking; the final blend was selected through within-validation screening and paired confirmation before the held-out test.

## Final held-out catalog evaluation

The final test ran the frozen policy with **22,252 query users**, **4,450,400 label-free candidate scores**, 44 user batches, and the full 3,200,019-interaction test partition. Scores were sealed before reading observed test outcomes. No model was refit or test-driven policy selection performed.

| Metric | Retrieval order | Retrieval-aware XGBoost |
|---|---:|---:|
| NDCG@5 (known) | 0.29089 | **0.29962** |
| NDCG@10 (known) | 0.24353 | **0.27663** |
| NDCG@20 (known) | 0.22919 | **0.25191** |
| Recall@5 (known) | **0.03586** | 0.03502 |
| Recall@10 (known) | 0.05166 | **0.06043** |
| Recall@20 (known) | 0.09025 | **0.09940** |
| Recall@10 (all novel positives) | 0.04419 | **0.05222** |

Paired user-bootstrap intervals, based on 21,652 eligible users and 2,000 resamples:

- **NDCG@10:** +0.03310 absolute; 95% CI [0.03174, 0.03449].
- **Recall@10 (known):** +0.00877 absolute; 95% CI [0.00803, 0.00948].

Full-budget Recall@200 was preserved. Recall@5 decreased slightly, so the selected policy did not improve every metric. This evaluates catalog ranking against historical observed positive interactions (rating ≥ 4.0). “Known” restricts positives to the training catalog; “all” includes novel positives beyond that catalog. Unobserved movies are not established dislikes. These metrics should not be interpreted as prospective online engagement or causal impact.

**Evidence:** [Final test report](reports/models/final_catalog_test.json) · [Evaluation protocol](PHASE7A.md) · [Frozen policy selection](reports/models/recommendation_selection.json)

## Serving and reliability benchmarks

The portable bundle occupies **247.53 MiB**. Local inference parity was verified for 16 reference users (eight warm, eight cold) and their 3,200 candidates, with zero candidate-key or rank mismatches and exact ranker-score parity.

| Metric | Original local inference | Portable inference |
|---|---:|---:|
| Sequential median | 295.15 ms | **56.21 ms** |
| Sequential p95 | 322.97 ms | **76.80 ms** |
| Engine startup | 3.65 s | **0.38 s** |

These are separate local sequential runs on the same 16 reference queries, excluding network and startup from query latency. They are not sustained throughput estimates.

**Container load and admission control:** each concurrency level used 192 measured attempts (three rounds). The FIFO queue improved admission, not model compute throughput.

| Concurrent requests | No queue success | Bounded queue success | Bounded queue successful p95 |
|---|---:|---:|---:|
| 1 | 100% | 100% | 75.4 ms |
| 2 | 50% | 100% | 135.7 ms |
| 4 | 25% | 100% | 247.4 ms |
| 8 | 12.5% | 100% | 491.9 ms |
| 16 | 6.25% | 50% | 477.5 ms |

No unexpected failures were observed; overload produced intentional 503 responses, and sequential recovery succeeded. Latency rises for admitted waiting requests. Accepted throughput remained approximately 16–17 requests/s in the queued benchmark.

**Evidence:** [Portable parity](reports/models/portable_inference_smoke.json) · [HTTP smoke](reports/models/api_smoke.json) · [Load comparison](reports/models/container_queue_benchmark.json)

## Monitoring and drift

![Grafana serving health dashboard showing throughput, queue occupancy, errors and latency](docs/images/serving-health.png)

The serving-health dashboard tracks target availability, worker activity, request outcomes, throughput, p95 histogram estimates, queue occupancy, capacity, and rejection reasons. Prometheus scrapes the authenticated metrics endpoint where API-key mode is configured.

![Grafana candidate drift dashboard showing sample sizes and distribution status](docs/images/candidate-drift.png)

The candidate-drift dashboard monitors **64 actual float32 ranker inputs and one raw ranker-score distribution**, separately for pooled, warm, and cold cohorts (195 PSI series at full readiness). It compares with a precision-aligned historical reference built from a disjoint validation-user split. The observer aggregates the first complete successful 200-candidate inference per distinct user in a 15-minute window, capped at 2,048 users. Each cohort needs at least 30 distinct users before PSI is reported. Metrics have fixed cardinality and do not export raw identifiers, candidate rows, histories, or individual scores.

The deployed integration replay verified 64 distinct warm/cold users, 12,800 candidate rows, 12 duplicate observations without recounting, exact HTTP recommendation parity, zero PSI difference against offline replay, and all 12 acceptance checks. In the paired local observer benchmark, median inference changed from 59.00 to 59.76 ms (+0.76 ms).

PSI warning/alert thresholds (0.10/0.25) are heuristic investigation triggers, not statistical evidence of degradation. The screenshots use a balanced historical replay; elevated warm or pooled PSI is not proof of real-world drift. Insufficient or expired cohorts omit PSI, rather than falsely reporting zero. No automated retraining or external alert notifications are configured.

<details>
<summary>Additional application and monitoring screenshots</summary>

**Cold-start user — popularity fallback**

![Cold-start recommendations](docs/images/recommendation-cold.png)

**Previously unseen user — same safe fallback route**

![Unseen user recommendations](docs/images/recommendation-unseen.png)

**Prometheus target health**

![Prometheus showing the RecommendIQ metrics target UP](docs/images/prometheus-target.png)

**Cohort-specific PSI diagnostics**

![Grafana top PSI distributions by pooled, warm and cold cohort](docs/images/candidate-drift-psi.png)

</details>

**Evidence:** [Operational smoke](reports/models/monitoring_smoke.json) · [Prometheus/Grafana smoke](reports/models/observability_smoke.json) · [Live-drift smoke](reports/monitoring/drift_serving_v2/http_observability_smoke.json)

## Run locally

### Prerequisites

- Python 3.12, `uv`, and Git; Docker Engine / Docker Desktop with Compose v2 for the full stack.
- The required Python dependencies are pinned in `uv.lock`; the Streamlit dashboard has its own environment.
- A trusted, generated serving bundle at `models/serving/recommendiq_frozen_v1/` (including `manifest.json`). The trained artifacts and user-history database are intentionally excluded from Git.
- For full observability: the matching `reports/monitoring/drift_serving_v2/reference.json`, configured local Compose secret files, and Grafana credentials.

```bash
git clone https://github.com/princeappiah181/RecommendIQ.git
cd RecommendIQ
uv sync --locked
```

If you already have a working checkout, use that checkout instead. **Cloning the code alone does not provide the generated serving bundle.** See [Reproducing artifacts](#reproducing-artifacts) below. Do not load or download untrusted serialized models.

### Option A: full Docker Compose stack (recommended)

These pins identify the verified reference build. For independently rebuilt artifacts, use the SHA-256 values printed by your own trusted build and ensure their provenance matches; do not bypass integrity verification.

```bash
export RECOMMENDIQ_BUNDLE_SHA256=d744f09cc9d355e1a66e477167c1676d8f7ec1948f9c5c7bd0a115ee342096bc
export RECOMMENDIQ_DRIFT_REFERENCE_SHA256=cde4966e40564abffd7f56868dd225522e3b2019c82fb479b22c29de538b8696
export RECOMMENDIQ_METRICS_TOKEN="${RECOMMENDIQ_API_KEY:-local-development-monitoring}"

printf 'Grafana admin password: '
read -s RECOMMENDIQ_GRAFANA_PASSWORD
printf '\n'
export RECOMMENDIQ_GRAFANA_PASSWORD

dc=(docker compose -f compose.recommendiq.yaml -f compose.monitoring.yaml -f compose.observability.yaml -f compose.drift.yaml)
```

For existing deployments use the **existing** Grafana admin password and the existing corrected file-backed secrets configuration. For a fresh deployment, inspect the `secrets:` / `file:` entries in `compose.observability.yaml` and create those local secret files with the matching scrape token and Grafana password, using private permissions readable by the relevant containers. Keep them out of Git. Read-only observer services require the compatible file-backed secret setup. If API-key authentication is enabled, use the same key for the API, dashboard, and scrape configuration. No-key mode is for private loopback development only.

Run in the same bash/zsh terminal:

```bash
"${dc[@]}" pull prometheus grafana
"${dc[@]}" run --rm --no-deps --entrypoint /bin/promtool prometheus check config /etc/recommendiq-drift/prometheus.yml
"${dc[@]}" run --rm --no-deps --entrypoint /bin/promtool prometheus test rules /etc/recommendiq-drift/alerts_test.yml

"${dc[@]}" build api dashboard
"${dc[@]}" up -d --no-build --wait
"${dc[@]}" ps
curl -fsS http://127.0.0.1:18000/health/ready
```

| Local interface | Address |
|---|---|
| Streamlit recommendation app | [localhost:18501](http://127.0.0.1:18501/) |
| FastAPI interactive documentation | [localhost:18000/docs](http://127.0.0.1:18000/docs) |
| Grafana serving health | [localhost:13000/d/recommendiq-serving/](http://127.0.0.1:13000/d/recommendiq-serving/) |
| Grafana candidate drift | [localhost:13000/d/recommendiq-drift/](http://127.0.0.1:13000/d/recommendiq-drift/) |
| Prometheus target status | [localhost:19090/targets](http://127.0.0.1:19090/targets) |
| Prometheus alert rules | [localhost:19090/alerts](http://127.0.0.1:19090/alerts) |

Grafana login is `admin` with your locally configured password. Try warm user **3799**, cold user **290**, and unseen user **200949** in the recommendation app. The app returns movies from historical MovieLens feedback, not current streaming availability.

Query the API directly (no-key local mode):

```bash
curl -fsS -X POST http://127.0.0.1:18000/v1/recommendations \
  -H 'Content-Type: application/json' \
  -d '{"user_id":3799,"top_k":10}' | python -m json.tool
```

For API-key mode, add `-H "X-API-Key: $RECOMMENDIQ_API_KEY"` to authenticated requests. Scores are within-query ranking scores, not calibrated probabilities or predicted movie ratings.

To stop the local stack while retaining its named volumes:

```bash
"${dc[@]}" stop
```

### Option B: API and Streamlit without Docker

This starts the original portable serving API (without the full monitoring overlay). Use two terminals in the repository root. Set the preceding bundle pin in both terminals; set the same API key in both if using key authentication.

**Terminal 1**

```bash
uv run uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

**Terminal 2**

```bash
export RECOMMENDIQ_API_URL=http://127.0.0.1:8000
uv run --project dashboard python -m streamlit run dashboard/app.py \
    --server.address 127.0.0.1 --server.port 8501 \
    --browser.gatherUsageStats false
```

Open [localhost:8501](http://127.0.0.1:8501/) for the UI, or [localhost:8000/docs](http://127.0.0.1:8000/docs) for the API.

### Reproducing artifacts

The source dataset, feature Parquet, experiment binaries, and serving database are generated locally and not distributed in the repository. Obtain MovieLens 32M under its dataset terms and place the four CSVs under `data/raw/ml-32m/` as specified in `configs/data.yaml`. Follow the existing data-ingestion and split workflow before generating features.

Once the validated chronological splits exist:

```bash
uv run python -m src.features.build \
    --sample-percentage 100 \
    --user-buckets 64 --movie-buckets 32 \
    --affinity-user-buckets 64 --validation-buckets 32 \
    --partition-content
uv run python -m src.models.prepare --sample-percentage 10
```

Restore or recreate the validated model experiments and retrieval/selection artifacts using the checked-in configurations, scripts and phase documentation. Use the validation-only catalog experiments in [PHASE6F4A](PHASE6F4A.md), [PHASE6F4B](PHASE6F4B.md), [PHASE6F4C](PHASE6F4C.md), and the sealed validation smoke in [PHASE7A](PHASE7A.md) as the serving parity reference. Do not rerun the held-out test for routine deployment or retune on test results.

With all required source artifacts in place, build the portable bundle and matching drift reference:

```bash
uv run python -m src.models.portable_inference --build
uv run python -m src.models.portable_inference --smoke
# Set RECOMMENDIQ_BUNDLE_SHA256 from the trusted build output.
uv run python -m scripts.validate_live_drift --build-reference
uv run python -m scripts.validate_live_drift --smoke
# Set RECOMMENDIQ_DRIFT_REFERENCE_SHA256 from the trusted reference output.
```

See [PHASE8B](PHASE8B.md) and [PHASE9F2A](PHASE9F2A.md) for exact dependencies and verification gates. Artifact generators refuse to overwrite existing evidence; preserve previously validated results. Reproduction requires the full upstream pipeline, not just these final build commands.

### Tests and integration validation

```bash
uv run ruff check .
uv run python -m pytest tests/ -q
```

For a fresh, otherwise idle full-stack deployment with the required sealed validation references and matching earlier reports, the documented end-to-end smoke verifies HTTP recommendation parity, queue counters, Prometheus metrics, Grafana provisioning, and PSI. It requires a fresh drift window and protects previous reports against overwrite:

```bash
uv run python -m scripts.smoke_live_drift
```

Follow [PHASE9F2B](PHASE9F2B.md) for the complete live deployment and integration procedure.

## Repository guide

| Path | Responsibility |
|---|---|
| `configs/` | Dataset, feature, model and experiment settings |
| `src/data/`, `src/analysis/` | Data ingestion, checks, splits and exploratory analysis |
| `src/features/` | Temporal features, optimized batching and validation |
| `src/models/`, `src/evaluation/` | Baselines, fitting, retrieval, ranking, evaluation and portable inference |
| `api/`, `dashboard/` | FastAPI serving and Streamlit client |
| `src/monitoring/` | PSI reference and bounded live observer |
| `deploy/`, `compose*.yaml` | Container and observability configuration |
| `scripts/`, `tests/` | Benchmarks, smoke checks and automated tests |
| `reports/` | Versioned aggregate evidence and selection manifests |
| `PHASE*.md` | Implementation, reproduction and verification checkpoints |

**Technology:** Python, SQL, DuckDB, Parquet, Polars, pandas, NumPy, SciPy, scikit-learn, LightGBM, XGBoost, FastAPI, Streamlit, Docker Compose, Prometheus, Grafana, uv, Ruff, and pytest.

## Scope and limitations

RecommendIQ is a production-oriented **local demonstration**, not an internet-facing production system. It serves frozen historical profiles and a training-known catalog; live feedback updates, new-item onboarding, online experiments, cloud deployment, external alert delivery, and automatic retraining are outside this release. The test protocol is observational, and model quality may differ for unobserved items, future catalogs, or a different user population.

The serving database and SVD factors contain information derived from historical user interactions. Keep the bundle and generated user-level artifacts private, review MovieLens redistribution terms, keep credentials outside version control, and use only trusted model files. A public service would require separate authorization, privacy, networking, and operational review.

**Project complete at Phase 9F.2B.**
