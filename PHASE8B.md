# RecommendIQ — Phase 8B: Portable serving bundle and latency baseline

Phase 8A passed all 517 repository tests and reproduced 3,200 candidate
rankings exactly. Its sequential local inference baseline was 295.1498 ms median,
322.9731 ms p95, and 3.6466 s engine startup. Phase 8B removes the serving-time
dependency on the full feature dataset and measures the same queries again.
No retraining or policy selection occurs.

## Design

The offline bundle builder uses only the 25,600,164 training events, validated
metadata and verified frozen model artifacts. It creates a private,
immutable, versioned directory with six files:

- serving.duckdb — six unchanged, full-training feature snapshots, latest
  per-user/movie training interactions, the real final training-boundary row,
  and catalog display metadata.
- catalog.npz — training-known movie IDs, support counts and genre indicators.
- factors.npz — exact selected full-training SVD artifact.
- xgboost_ranker.joblib — exact selected XGBoost artifact.
- ranker_manifest.json — original ranker experiment manifest.
- manifest.json — policy, 64-feature contract, settings, dependency versions,
  inventory, hashes, training cutoff, and source provenance.

The serving_history table physically groups latest pairs by user. For each
request, the portable inference engine materializes only the requested user's
latest training pairs. If the requested user differs from the user of the
true final training interaction, that genuine boundary row is included to
preserve the existing MAX(timestamp) checks. This is a query-local compatibility
relation called train_split, **not a complete training event table**. The
original inference engine reads it only for user-specific latest history and
the temporal guard. All historical and genre statistics come from the original
full-training snapshots, not from the query-local table. The inherited engine
uses the same candidate builder, feature SQL, 64 float32 predictors, ranking
percentiles, weights and tie break as Phase 8A. No existing validated files
need to be changed.

Serving opens the DuckDB artifact read-only, verifies all payload checksums
before loading the models, requires matching dependency versions, and
allocates temporary working storage outside the bundle. Serving does not read
the original Parquet files, selection reports or validation/test interactions.
The smoke comparison is separate and reads only the previously
saved, label-free validation score artifacts. The package retains training
user history and factors, so keep the bundle private and check dataset
redistribution terms before distributing it.

Joblib deserialization is appropriate only for one's own trusted artifact:
a checksum manifest alone does not authenticate malicious files modified
together with their manifest. Use the SHA256 printed during a trusted build
as an explicit pin at deployment. Python code and compatible pinned
versions are still required, and cross-platform deployment must be verified.

## Install and validate

From the project root:

    uv run ruff check --fix src/models/portable_inference.py tests/test_portable_inference.py
    uv run ruff format src/models/portable_inference.py tests/test_portable_inference.py
    uv run ruff check .
    uv run python -m pytest tests/test_portable_inference.py -q
    uv run python -m pytest tests/ -q

## Build the local serving bundle

    uv run python -m src.models.portable_inference --build

The builder publishes to models/serving/recommendiq_frozen_v1 only after the
database snapshot inventory, model checksums, self-contained loading and
pre-publication unseen-user fallback checks pass. It will not overwrite an
existing bundle. Keep the generated binary bundle out of Git.

## Run portable inference parity and latency smoke

    uv run python -m src.models.portable_inference --smoke

The smoke processes the same eight warm and eight cold reference queries as
Phase 8A, checks the complete 3,200 candidate rows and ranks, verifies repeated
requests and top-K prefix stability, tests a training-unseen user, and records
portable versus local latency and startup. The old and new timings are separate
sequential local runs, not a production throughput or network load benchmark.
No speedup is assumed in advance. Report:

reports/models/portable_inference_smoke.json

If parity fails, do not relax the checks or change the recommendation weights.
Investigate the serving migration and retain the existing Phase 8A baseline.

## Run a local recommendation query

    uv run python -m src.models.portable_inference --user-id 3799 --top-k 10
    uv run python -m src.models.portable_inference --user-id 200949 --top-k 10

A bundle can be moved to any accessible directory, then loaded with
--bundle /absolute/path/to/recommendiq_frozen_v1. To pin its trusted
manifest, also supply --expected-manifest-sha256 HASH_FROM_BUILD_OUTPUT.
Only the bundle and installed application code/dependencies are needed for
these CLI queries. They use the historical frozen timestamp, not live history.

For future API integration use:

    from src.models.portable_inference import PortableRecommendationEngine

    with PortableRecommendationEngine.open("/path/to/recommendiq_frozen_v1") as engine:
        result = engine.recommend(3799, top_k=10)

Each engine uses one serialized DuckDB connection with query-local temp
relations. The API should initialize once per process, enforce controlled
concurrency, and close it on shutdown. No network load tests have been run.

## Packaging environment verification

Python compilation and six isolated catalog/file-integrity checks passed.
DuckDB, pytest, Ruff and XGBoost were unavailable in the packaging environment;
the synthetic real-engine integration tests and full bundle build/smoke must be
verified on the user's project machine.
