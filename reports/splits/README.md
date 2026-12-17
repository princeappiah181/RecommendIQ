
# RecommendIQ — Chronological Data Splitting

## Objective

Create reproducible, temporally ordered training,
validation and test datasets for realistic future
preference prediction.

## Splitting Strategy

Global chronological splitting was performed using
an approximately 80/10/10 partitioning strategy.

| Partition | Ratings | Users | Movies |
|---|---:|---:|---:|
| Training | 25,600,164 | 170,491 | 50,977 |
| Validation | 3,200,021 | 22,919 | 54,803 |
| Test | 3,200,019 | 22,252 | 63,300 |

Total interactions: 32,000,204.

## Temporal Boundaries

- Training cutoff: 2018-10-03 07:21:45 UTC
- Validation cutoff: 2020-11-05 19:45:35 UTC
- Final observation: 2023-10-13 02:29:07 UTC

Interactions sharing identical timestamps remain
within the same partition.

## Target Construction

Three supervised learning targets are supported:

- Regression: original movie rating.
- Classification: rating >= 4.0.
- Ranking: graded relevance from 0 to 3.

| Rating | Binary Target | Relevance |
|---|---:|---:|
| 0.5–2.5 | 0 | 0 |
| 3.0–3.5 | 0 | 1 |
| 4.0 | 1 | 2 |
| 4.5–5.0 | 1 | 3 |

## Class Distribution

| Partition | Positive | Negative |
|---|---:|---:|
| Training | 49.84% | 50.16% |
| Validation | 50.55% | 49.45% |
| Test | 48.81% | 51.19% |

The observed preference labels remain approximately
balanced across all partitions.

## Cold-Start Analysis

Cold-start categories are defined relative to
the original training partition.

| Category | Validation | Test |
|---|---:|---:|
| Warm start | 15.03% | 9.78% |
| Cold user | 78.81% | 76.41% |
| Cold movie | 2.83% | 4.55% |
| Double cold start | 3.32% | 9.25% |

Approximately 85.67% of test interactions involve
users absent from the original training dataset.

This motivates hybrid recommendation methods,
user onboarding strategies and history-aware
evaluation.

## Integrity Validation

All seven automated integrity checks passed:

- Record conservation
- Nonempty partitions
- Training-before-validation ordering
- Validation-before-test ordering
- Interaction uniqueness
- Complete source coverage
- Valid target construction

No missing records, duplicate interactions or
invalid targets were detected.

## Computational Performance

- Execution time: 26.55 seconds
- Total partition storage: approximately 162 MiB
- Unit tests: 61 passed
- Integrity checks: 7 passed

## Reproducibility

The pipeline records timestamp boundaries, source
and output SHA-256 checksums, partition statistics
and integrity validation results.

Run the pipeline using:

    uv run python -m src.data.split

## Methodological Limitations

Temporal partition integrity does not independently
guarantee leakage-free feature engineering.

MovieLens does not provide complete historical
catalog availability information.

Cold-start categories must be recalculated if
the model is retrained using validation data.

Future feature construction must use only
information available at prediction time.
