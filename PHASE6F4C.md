# RecommendIQ — Phase 6F.4C: Conservative retrieval-aware reranking

The 1% and 10% Phase 6F.4B experiments successfully scored every candidate,
but the original retrieval order was stronger than supervised reranking.
At 10% validation, original catalog NDCG@10 was 0.28130, compared to 0.25722
for the direct XGBoost ranker and 0.25188 for the existing three-model fusion.
All four supervised-policy differences against retrieval were negative with
95% paired user-bootstrap intervals excluding zero.

This additive experiment tests whether retaining the original retrieval signal
can improve on that baseline. It directly reuses the verified, label-free
scored Parquet runs. No new model fit or prediction, no candidate regeneration,
no dependencies, no read of the test partition.

## Install and evaluate

Copy the new files into their existing paths. From the repository root:

```sh
uv run ruff format src/models/retrieval_aware_reranking.py tests/test_retrieval_aware_reranking.py
uv run ruff check .
uv run python -m pytest tests/test_retrieval_aware_reranking.py -q
uv run python -m pytest tests/ -q
uv run python -m src.models.retrieval_aware_reranking --sample-percentage 1 --repetitions 2000
```

After the pilot passes:

```sh
uv run python -m src.models.retrieval_aware_reranking --sample-percentage 10 --repetitions 2000
```

## Fixed policies and decision rule

Convert retrieval rank (negative rank so earlier items score higher), direct
ranker score, and existing three-model fusion score to per-user percentiles.
Use average ranks to preserve ties, then ascending movie ID as the final
ranking tie-break, as in the original ranking experiments.

For alpha in {0.10, 0.25, 0.50}, blend either the normalized direct XGBoost
ranker score or the normalized existing supervised fusion score:

```text
score = (1 - alpha) * retrieval_percentile + alpha * supervised_percentile
```

Use both all-user routing and warm-user-only routing (cold users retain
their original retrieval order exactly). This gives 12 fixed challengers plus
the original retrieval baseline, with no additional weight search.

Every policy uses exactly the same retrieved candidate set. The script verifies
the preceding feature and scoring artifacts, hashes, selected policies, and
reproduces the earlier catalog ranking metrics. Full-budget recall at 200 must
be identical across all policies.

Catalog binary NDCG@10 remains the primary metric. It measures observed novel
liked items using all reachable known catalog positives for its ideal
denominator. Unobserved movies receive zero positive credit, but are not
claimed to be negative labels. Recall@5/10/20/200, all-novel recall, eligible
warm/cold metrics, and original candidate coverage are also recorded.

To limit the newest policy-search optimism, eligible validation users are
partitioned deterministically into disjoint screening and confirmation halves,
stratified by warm/cold status. The screening winner maximizes macro NDCG@10.
Only that winner is checked against retrieval on confirmation users using a
paired user bootstrap. Recommend a challenger only when the confirmation
95% CI lower bound exceeds zero AND confirmation macro Recall@10 does not
decrease. Otherwise recommend the original retrieval order. No new production
selection file is automatically written. The 1% pilot is diagnostic only;
the 10% run is eligible for review and a later freeze decision.

These halves are a within-stage validation stability check, not an independent
test set. Previous model and retrieval choices used overlapping validation
data; the independent final temporal test remains reserved. A retained
retrieval baseline is a successful outcome, not a reason for unlimited tuning.

## Expected invariants

| Validation sample | Query users | Scored candidates | Known recall at 200 |
|---|---:|---:|---:|
| 1% | 228 | 45,600 | 0.3827120784089756 |
| 10% | 2,308 | 461,600 | 0.3694177824255829 |

The new JSON report is `reports/models/retrieval_aware_reranking_NNNpct.json`.
It includes policy definitions, per-cutoff/cohort metrics, screening and
confirmation summaries, the single winner's confirmation CI (if applicable),
the recommended policy, source checksums and runtime. Existing reports and
Parquet artifacts are not changed or overwritten.
