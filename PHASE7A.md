# RecommendIQ — Phase 7A: Frozen final catalog evaluation

## Objective

Evaluate the selected end-to-end recommendation policy once on the complete
chronological test partition (3,200,019 observed interactions), without refitting
models, tuning weights, or incorporating validation history. This evaluates
catalog retrieval plus reranking rather than observed-interaction-only ranking.

Frozen policy:

- Retrieval: rrf_dot_popularity_cosine, 200 candidates, popularity fallback.
- Reranking: retrieval_ranker_all_users_a25.
- Score: 0.75 × within-user retrieval percentile + 0.25 × within-user XGBoost
  ranker percentile. Equal scores use ascending movie ID as the tie-break.
- Full-training SVD, saved 10%-sample ranker, frozen 64-feature inference contract.
- Query timestamp: one second after the training cutoff (1538551306). No
  validation outcomes are used as history, even when evaluating the test split.

The final test uses all unique users in the test split. Their IDs define a
retrospective query cohort; their observed movie/rating outcomes are not loaded
for scoring. Scoring is completed and written to label-free, checksummed
Parquet shards before the outcome-based evaluation. This is an offline,
observed-positive protocol, not an online experiment or a prospective cohort.

## Install and run the validation smoke only

From the repository root, copy the new files into the existing paths.

```sh
uv run ruff check --fix src/models/final_catalog_evaluation.py tests/test_final_catalog_evaluation.py
uv run ruff format src/models/final_catalog_evaluation.py tests/test_final_catalog_evaluation.py
uv run ruff check .
uv run python -m pytest tests/test_final_catalog_evaluation.py -q
uv run python -m pytest tests/ -q
uv run python -m src.models.final_catalog_evaluation --validation-smoke --batch-users 64
```

The smoke run uses the original 1% validation sample (228 query users, 32,649
observations and 45,600 candidate rows), verifying exact candidate keys,
retrieval ranks, final ranks, numerical XGBoost parity and prior metrics across
four batches. It applies the **locked 10% winner** even though the earlier 1%
screening selected a different policy. Expected metrics at cutoff 10:

| Policy | NDCG known | Recall known |
|---|---:|---:|
| retrieval_order | 0.29696 | 0.06149 |
| retrieval_ranker_all_users_a25 | 0.33810 | 0.06989 |

Report: reports/models/final_catalog_validation_smoke.json

The smoke must complete successfully before the test can be authorized. Both
the smoke and final runs protect existing report/artifact locations from
overwriting. If a run fails, diagnose the failure; do not suppress validation or
relax parity and provenance checks merely to get a result.

## Full held-out test — only after the smoke passes

```sh
uv run python -m src.models.final_catalog_evaluation --execute-final-test --batch-users 512
```

The test flag is deliberately explicit. The evaluator checks the passed
multi-batch smoke and its matching frozen selection before registering test
data. It scores all test users in bounded batches. It does not perform any
policy selection. Do not tune on this test report, including if performance is
worse than expected.

Metrics compare the original retrieval order and the locked recommendation
policy on identical candidate pools. Report macro binary NDCG and recall at
5/10/20, full candidate recall at 200, warm/cold results, all-novel recall,
retrieval oracle NDCG, catalog coverage, and paired user-bootstrap intervals for
NDCG@10 and recall@10. Binary NDCG uses all known novel positives in the ideal
denominator, not just positives retrieved. Unobserved movies receive zero credit;
they are not interpreted as explicit dislikes. Recall known excludes positives
outside the training-known catalog; recall all includes them.

Report: reports/models/final_catalog_test.json

Generated shard inventories and reports retain model, data and selection
hashes, with no rating, liked or relevance columns in scored artifacts. Keep
the generated Parquet files local; only code, tests and concise reports belong
in Git. The regression and classification tasks are not separately tested by
this runner and do not influence the frozen selected reranker.

## Local verification note

Python syntax and isolated score/metric/Parquet integrity checks were performed
before packaging. DuckDB, Ruff, and pytest were unavailable in the packaging
environment, so the full integration suite and multi-batch smoke must be run on
the project machine.
