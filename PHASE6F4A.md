# RecommendIQ — Phase 6F.4A: Catalog candidate feature generation

This additive patch assumes the completed Phase 6F.3 retrieval selection, full
feature manifest, saved 1% and 10% retrieval benchmarks and verified full-training
SVD factors are present. It does not alter existing features, retrieval policies,
trained models or the reserved test partition.

## Install and verify

From the RecommendIQ project root, copy the two new files at their existing
relative paths. Then run:

```sh
uv run ruff format src/models/candidate_features.py tests/test_candidate_features.py
uv run ruff check .
uv run python -m pytest tests/test_candidate_features.py -q
uv run python -m pytest tests/ -q
uv run python -m src.models.candidate_features --sample-percentage 1
```

After the pilot passes, run:

```sh
uv run python -m src.models.candidate_features --sample-percentage 10
```

Expected from the supplied benchmarks (not newly measured here):

| Sample | Query users | Candidates at K=200 | Observed parity rows | Selected retrieval recall known macro@200 |
|---|---:|---:|---:|---:|
| 1% | 228 | 45,600 | 32,649 | 0.38271 |
| 10% | 2,308 | 461,600 | 347,082 | 0.36942 |

Each successful run creates an immutable directory
`data/processed/features/candidates/validation_NNNpct/` containing
`candidates.parquet` and `manifest.json`, plus an audit
`reports/models/candidate_features_NNNpct.json`. Do not overwrite an existing
run or commit the Parquet data. The audit includes source and artifact hashes,
feature schema, all per-feature parity measurements, cohort counts and the
reproduced fixed-cutoff retrieval metrics.

## Feature and evaluation contract

The candidate output consists of 68 columns: userId, movieId, timestamp,
retrieval_rank, and the original 64 model predictors in their required order.
Neither rating, liked nor relevance is part of the candidate artifact.
Retrieval rank and IDs/timestamp are metadata, not model predictors.

For prospective catalog queries the timestamp is one second after the full
training boundary. This is a deliberately fixed offline snapshot; retrospective
validation user IDs define the evaluation population but actual future rating
timestamps are not used as candidate query times. Training history, movie
metadata and the genre bridge build the predictors using the exact existing
frozen evaluation feature functions. Those functions require interaction-shaped
input internally, so their three target fields are typed NULL placeholders.

Observed validation feature parity is a separate diagnostic at the stored
interaction timestamps. Every predictor (integer exact; float tolerance as in
the frozen feature manifest) is compared after reconstructing it from keys and
masked targets. A mismatch, missing or duplicated key, null/nonfinite feature,
unexpected schema, artifact mismatch or retrieval benchmark mismatch fails
the run without publishing an incomplete candidate dataset.

Observed held-out liked labels are loaded only after candidate generation and
feature construction, to reproduce the prior recall evaluation. Unobserved
catalog items are never assigned negative labels. Training-seen movies are
excluded; candidate list depth and selected RRF weighting remain unchanged.
The training-known catalog uses supplied MovieLens metadata, which may include
release-year anomalies; the audit reports candidate rows with that flag. This
is an offline catalog evaluation, not a claim of historical metadata
availability or actual online recommendation performance.

The next stage (6F.4B) will load the frozen selected regression, classification
and ranking artifacts, combine their point-in-time candidate predictions with
the already chosen percentile-rank fusion, and compare retrieval-only vs
reranked catalog quality on the same candidate pool. No final test evaluation
is performed in this stage.
