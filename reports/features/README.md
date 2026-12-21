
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
