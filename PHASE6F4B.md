# RecommendIQ — Phase 6F.4B: End-to-end candidate scoring

This additive patch uses the passed Phase 6F.4A 1% and 10% candidate feature
artifacts. It does not regenerate features, refit models, change prior
selections, use test data, or require any new dependencies.

## Install and run

Copy the two new Python files to their existing relative project paths.
From the RecommendIQ repository root:

```sh
uv run ruff format src/models/catalog_reranking.py tests/test_catalog_reranking.py
uv run ruff check .
uv run python -m pytest tests/test_catalog_reranking.py -q
uv run python -m pytest tests/ -q
uv run python -m src.models.catalog_reranking --sample-percentage 1 --repetitions 2000
```

After the pilot passes:

```sh
uv run python -m src.models.catalog_reranking --sample-percentage 10 --repetitions 2000
```

Each run uses the SAME frozen models selected on the 10% validation
experiment, including during the 1% pilot. No 1% model refit or policy change.

## Model and evaluation contract

- Candidate retrieval: previously selected RRF (SVD-dot, popularity, SVD
  cosine), maximum 200 unique training-catalog movies per query, with
  popularity fallback for users without factors.
- Rating: original history+affinity residual LightGBM correction to shrunk
  user/movie bias for warm users; statistics for cold users; clip [0.5, 5].
- Preference: original XGBoost probability for warm users; smoothed movie
  positive rate for cold users.
- Direct ranker: original XGBoost ranker.
- Selected fusion: per-user average of the three score percentiles, with
  average ranks for ties and ascending movie ID as the final tie break.

The scoring matrix projects exactly the original 64 features as float32.
Statistical priors use full-precision stored features and the frozen alpha.
The code verifies the candidate manifest, report, file checksum, feature
parity, both dataset audits, selected model metadata, model artifacts and
ranking-comparison evidence before inference. The validated candidate keys
and fixed timestamp are conserved. Validation target data is accessed only
after the score vectors and rank orders have been constructed.

The fixed catalog candidate pool is compared under its retrieval order,
each of the three individual score components, and the selected fusion.
No additional tuning or post-hoc policy selection is performed here.

Evaluation uses observed novel liked items (latest interaction per user/movie,
excluding seen training pairs). Known positives are those in the
full-training catalog; all-novel recall also includes held-out positives
outside that catalog. Unobserved items receive zero observed-positive credit;
they are not assumed to be confirmed negative labels.

Catalog binary NDCG uses all reachable known positives per user for the ideal
denominator, including positives missed by retrieval. The reported candidate
oracle ranks all retrieved positives first, exposing the retrieval-imposed
ceiling. These metrics are NOT directly comparable to prior NDCG on observed
held-out reranking lists with graded relevance. NDCG and known-positive recall
are macro averages over users with at least one known novel positive.
The paired NDCG@10 bootstrap resamples those same eligible user queries.
Both warm and cold cohort metrics are included in the JSON report.

The previous retrieval recall and other metrics at K=200 must reproduce
exactly and remain unchanged for every reranking method. The top-K metrics
may improve or worsen; successful execution is not evidence that fusion
outperforms retrieval order. Since the frozen models and candidate selection
were chosen on validation, these are exploratory validation results, not an
independent generalization estimate. The final test partition stays untouched.

## Expected invariants (not newly measured here)

| Sample | Query users | Candidate rows | Known recall at 200 |
|---|---:|---:|---:|
| 1% | 228 | 45,600 | 0.3827120784089756 |
| 10% | 2,308 | 461,600 | 0.3694177824255829 |

Each passed run creates:
- `data/processed/features/recommendations/validation_NNNpct/ranked_candidates.parquet`
- `data/processed/features/recommendations/validation_NNNpct/manifest.json`
- `reports/models/catalog_reranking_NNNpct.json`

The Parquet artifact contains all candidate rows in selected recommendation
order with original retrieval rank, new recommendation rank, fixed query
timestamp, cold-user metadata, and the four prediction/fusion scores. It never
contains actual rating, liked, or relevance. Filter recommendation_rank <= K
to inspect the Top-K output. Commit small JSON reports, not the generated
Parquet or model binaries. An existing run is never silently overwritten.
