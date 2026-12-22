
# Feature Engineering

## Overview

RecommendIQ implements historical and content-based
feature engineering for personalized recommendation,
rating prediction, classification, and learning to rank.

The feature pipeline uses DuckDB for scalable processing
and strict temporal controls for rating-derived features.

## Phase 5A: Historical Features

A total of 21 historical features are constructed:

- 9 user-level features
- 9 movie-level features
- 3 global historical features

Training features use expanding historical windows
that exclude the current timestamp and future observations.

Validation and test features use frozen training-only
historical snapshots.

Cold-start entities receive explicitly defined fallback
values and cold-start indicators.

## Phase 5B: Movie Content Features

A total of 28 content features are constructed:

- 19 multi-hot genre indicators
- Genre count
- Missing genre indicator
- Release year
- Release decade
- Missing release year indicator
- Movie age
- Future-release indicator
- Title character count
- Title word count

Static movie metadata is computed once per movie.
Temporal movie age is derived using the prediction timestamp.

## Feature Inventory

| Feature group | Count |
|---|---:|
| Historical features | 21 |
| Content features | 28 |
| Total constructed features | 49 |

The final model predictor set will be determined
through feature selection and ablation experiments.

## Catalog Metadata Quality

| Metric | Value |
|---|---:|
| Total movies | 87,585 |
| Valid extracted release years | 86,968 |
| Missing or invalid release years | 617 |
| Movies with genre information | 80,505 |
| Movies without genre information | 7,080 |
| Mean genre count | 1.6794 |
| Earliest extracted release year | 1874 |
| Latest extracted release year | 2023 |
| Mean title character count | 18.3288 |

## Full-Dataset Metadata Diagnostics

| Partition | Interactions | Missing year | Missing genre | Future release |
|---|---:|---:|---:|---:|
| Train | 25,600,164 | 6,156 | 16,619 | 960 |
| Validation | 3,200,021 | 12,262 | 19,772 | 41 |
| Test | 3,200,019 | 16,748 | 19,107 | 13 |
| Total | 32,000,204 | 35,166 | 55,498 | 1,014 |

All original interactions are preserved.

## Missing Metadata Policy

- Missing release years use a sentinel value of -1.
- Missing genres use an all-zero genre vector.
- Missing metadata indicators are retained.
- Movies are not removed because of incomplete metadata.
- Release years are extracted using conservative parsing.

## Temporal Anomalies

A total of 1,014 interactions have recorded release
years later than their interaction years.

These represent approximately 0.00317% of all interactions.

The original records are preserved. Invalid movie ages
are represented using a sentinel value of -1.

The future-release indicator is initially designated
as a diagnostic variable rather than a model predictor.

Before model training, release-year and decade predictors
will be masked for temporally inconsistent interactions.

Sensitivity analysis will evaluate the impact of
excluding these anomalous records.

## Temporal Limitations

MovieLens movie metadata represents a retrospective
catalog snapshot.

Historical availability of title and genre annotations
cannot be independently verified.

Release years alone do not establish exact movie
availability at historical recommendation timestamps.

Candidate availability will therefore be handled
separately during ranking evaluation.

## Testing

| Test suite | Passing tests |
|---|---:|
| Configuration | 7 |
| Data ingestion | 9 |
| Data validation | 14 |
| Exploratory analysis | 11 |
| Chronological splitting | 20 |
| Historical features | 31 |
| Content features | 25 |
| Total | 117 |

All Ruff checks passed.

The content feature smoke test processed the complete
movie catalog and 120,000 sampled interactions in
2.13 seconds.

Full-scale feature materialization and performance
benchmarking remain pending.


## Phase 5C: Personalized User-Genre Affinity

RecommendIQ constructs personalized interaction-level
features by combining historical user preferences
with candidate movie genres.

### Methodology

Movie genre indicators are transformed into a normalized
movie-genre bridge containing one row per genre membership.

Historical user-genre statistics include:

- Rating counts
- Rating sums
- Positive rating counts

Training features use strictly historical expanding windows
that exclude current and simultaneous interactions.

Validation and test features use frozen training-only
user-genre snapshots.

Genre preferences are smoothed toward historical
user-level averages using an initial smoothing strength
of 10.0.

### Affinity Feature Inventory

| Feature | Description |
|---|---|
| affinity_genre_count | Candidate genre count |
| affinity_seen_genre_count | Historically observed genres |
| affinity_unseen_genre_count | Unobserved candidate genres |
| affinity_genre_coverage | Historical genre coverage |
| affinity_support_sum | Total genre membership support |
| affinity_support_mean | Mean genre support |
| affinity_support_max | Maximum genre support |
| affinity_rating_mean | Mean smoothed genre rating |
| affinity_rating_min | Minimum smoothed genre rating |
| affinity_rating_max | Maximum smoothed genre rating |
| affinity_rating_std | Genre preference variability |
| affinity_rating_weighted | Support-weighted preference |
| affinity_positive_ratio | Smoothed positive rating ratio |
| affinity_rating_deviation | Preference relative to user mean |
| affinity_is_cold | Missing candidate genre history |

### Movie-Genre Bridge

| Metric | Value |
|---|---:|
| Genre memberships | 147,090 |
| Movies with genres | 80,505 |
| Unique genres | 19 |

### Real-Data Smoke Test

A deterministic approximately 1% user sample was used,
preserving complete interaction histories for selected
users across chronological partitions.

| Partition | Interactions | Users |
|---|---:|---:|
| Train | 267,167 | 1,753 |
| Validation | 26,549 | 214 |
| Test | 27,972 | 203 |
| Total | 321,688 | |

All sampled interactions were preserved.

No null or nonfinite affinity feature values were detected.

Total smoke test execution time: 8.04 seconds.

### Frozen User-Genre Snapshot

| Metric | Value |
|---|---:|
| User-genre pairs | 28,838 |
| Users | 1,753 |
| Mean genre support | 25.0622 |
| Maximum genre support | 1,518 |

### Warm-Start Genre Coverage

| Partition | Mean coverage | Cold affinity percentage |
|---|---:|---:|
| Train | 96.97% | 0.8297% |
| Validation | 97.01% | 2.2056% |
| Test | 97.92% | 1.4355% |

Warm-start users demonstrate substantial historical
genre coverage in the sampled interactions.

Cold-start users receive user-level or global historical
fallback preferences.

### Temporal Integrity

Automated tests verify:

- Current rating mutation invariance
- Future rating mutation invariance
- Same-timestamp exclusion
- Frozen training-only evaluation snapshots
- Exclusion of validation history from test features
- Temporal boundary enforcement
- Target preservation
- Interaction record conservation

### Updated Feature Inventory

| Feature group | Count |
|---|---:|
| Historical features | 21 |
| Content features | 28 |
| Personalized genre affinity | 15 |
| Total engineered features | 64 |
| Original interaction columns | 6 |
| Expected total columns | 70 |

### Testing

| Test suite | Passing tests |
|---|---:|
| Configuration | 7 |
| Data ingestion | 9 |
| Data validation | 14 |
| Exploratory analysis | 11 |
| Chronological splitting | 20 |
| Historical features | 31 |
| Content features | 25 |
| Genre affinity | 36 |
| Total | 153 |

All Ruff checks passed.

All 153 project tests passed in 7.45 seconds.

### Limitations

The user-based smoke test preserves sampled user
histories but does not reproduce full-dataset movie
and global historical statistics.

The smoothing parameters are initial engineering
choices and require experimental validation.

Multi-genre interactions contribute to multiple
genre histories. Genre support therefore represents
memberships rather than distinct historical movies.

Movie metadata is obtained from a retrospective
catalog snapshot.

Full-scale computational performance and memory
requirements remain to be evaluated.

The final predictor set will be determined through
feature selection and ablation experiments.


## Scalable Historical Feature Engineering

The historical feature pipeline implements entity-preserving hash-based batching, intermediate Parquet materialization, timestamp-level global aggregation, and point-in-time feature computation.

### Numerical Reproducibility

An initial scalability experiment identified 13 intermittent discrepancies in the historical user-rating standard deviation feature. To improve numerical reproducibility, floating-point standard deviation aggregation was replaced with an integer-moment formulation that exploits the discrete half-step MovieLens rating scale.

The revised implementation preserves strict timestamp exclusion and population standard deviation semantics.

### Scalability Results

| Sample | Interactions | Reference (s) | Optimized (s) | Speedup |
|---|---:|---:|---:|---:|
| 1% | 267,167 | 3.9058 | 2.1637 | 1.8051× |
| 1% | 267,167 | 3.9440 | 2.0873 | 1.8895× |
| 5% | 1,313,867 | 33.0025 | 11.2416 | 2.9357× |
| 5% | 1,313,867 | 32.6807 | 11.2365 | 2.9084× |
| 10% | 2,639,448 | 98.2335 | 25.9689 | 3.7827× |

### Validation Summary

- All 192 project unit tests passed.
- All five scalability configurations passed.
- All three additional reproducibility experiments passed.
- Zero observed numerical differences across all 21 historical features in the final comparisons.
- Maximum observed computational speedup: 3.7827×.
- Maximum observed runtime reduction: 73.5641%.
- Largest validated workload: 2,639,448 training interactions.
- Mean repeated-experiment speedup: approximately 2.90×.

### Limitations

The benchmarks were conducted on deterministic user-based subsets of the training dataset. Global and movie-level historical statistics were therefore computed within each sampled dataset.

The reported results establish reference–optimized equivalence for the evaluated workloads but do not establish full-dataset scalability.

Peak memory measurements represent cumulative process-level observations rather than isolated measurements of each implementation.

The original intermittent numerical discrepancy's root cause remains unconfirmed. Nevertheless, no discrepancies were observed after integrating the integer-moment formulation.

The original failed benchmark and subsequent successful experiments are retained for reproducibility.