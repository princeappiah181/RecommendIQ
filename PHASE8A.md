# RecommendIQ — Phase 8A: Frozen local recommendation inference

## Objective

Convert the independently evaluated recommendation policy into a reusable,
label-free query engine. The selection remains the same as Phase 7A:
fixed-budget (200) RRF retrieval with SVD dot, popularity and SVD cosine,
followed by 75% retrieval percentile and 25% direct XGBoost ranker percentile.
The ranker operates on the validated 64 predictors. No fitting or policy changes
are allowed. Equal scores use ascending movie ID as the tie break.

The original temporal training cutoff remains frozen at 1538551305. The logical
query timestamp is 1538551306 for every request. A training-known user receives
history-conditioned features and, when factors are available, personalized
retrieval. A user with no training history receives popularity retrieval and
the same frozen all-user ranker applied to cold-start features. A training-known
user with no usable latent vector also receives the popularity retrieval
fallback. A user who has seen every training-known movie receives an empty
recommendation list.

This is a local serving baseline, not a deployed production API or online
experiment. It loads frozen snapshots, model artifacts and the catalog once per
engine instance. It reads only the existing training Parquet files for
per-user history and the original timestamp guards. The evaluation outcomes
are not needed, and no validation or test data rows are queried. The smoke test
reads only the earlier validation smoke's saved label-free scores as an oracle.

The startup checks frozen selection reports, model provenance, hashes, exact
training row count and cutoff, movie metadata, feature semantics and the passed
Phase 7A smoke. The SVD loader is strictly read-only: it cannot refit if the
artifact is absent. Joblib is deserialized only using the existing trusted
local ranker artifact verifier. No dependencies or existing files are replaced.

## Install

Extract the ZIP into the RecommendIQ root. Then run:

```sh
uv run ruff check --fix src/models/inference.py tests/test_inference.py
uv run ruff format src/models/inference.py tests/test_inference.py
uv run ruff check .
uv run python -m pytest tests/test_inference.py -q
uv run python -m pytest tests/ -q
```

The new tests check request bounds, real synthetic DuckDB feature generation,
unseen item conservation, known and cold users, repeatability, top-K truncation,
empty catalog availability, closing the engine, parity, and deterministic
warm/cold smoke selection.

## End-to-end inference smoke

```sh
uv run python -m src.models.inference --smoke
```

The engine independently regenerates the complete 200-candidate set and scores
for eight warm users and eight cold users from the earlier 1% validation smoke
artifact (3,200 total candidate rows). The score oracle contains no targets.
Candidate keys, retrieval ranks, final recommendation ranks and scores must
match. It also checks that a 10-result response is exactly the prefix of a
200-result response, and that a training-unseen user follows the expected
fallback. Any mismatch is a hard failure.

The smoke report (reports/models/inference_smoke.json) contains provenance,
parity, startup seconds, process peak memory, and sequential request latency
(median, p95, min and max in milliseconds, excluding initialization and network
transport). Sixteen queries are an engineering smoke sample rather than a
robust production load test. A passed run will not overwrite an existing report.

## CLI inference (after the smoke passes)

```sh
uv run python -m src.models.inference --user-id 1 --top-k 10
uv run python -m src.models.inference --user-id 2147483647 --top-k 10
```

The first example uses a positive user ID; whether it is warm depends on the
frozen training population. The second is a training-unseen ID on MovieLens 32M.
The result reports whether the user is cold, whether retrieval personalized,
number of previously seen training movies, query timestamp, candidate count,
the fixed policies, and recommended movie IDs, titles, genres and rank.
Scores are within-query ranking scores, not calibrated probabilities or predicted
ratings. Raw ranker scores are diagnostic.

Each CLI invocation initializes its own engine. The later API will keep the
engine resident across requests. The method itself can be used as follows:

```python
from src.models.inference import RecommendationEngine

with RecommendationEngine.open() as engine:
    result = engine.recommend(user_id=1, top_k=10)
    for movie in result.recommendations:
        print(movie.rank, movie.title, movie.score)
```

One engine serializes access to its DuckDB connection; no parallel query or
network load claims are made. The next phase will use the measured latency
to design a serving-only portable snapshot, then expose the inference engine
via FastAPI. The independently evaluated policy will not be tuned on test data.

## Verification before packaging

Python compilation and 13 isolated request, score parity and Parquet/cohort
checks passed. DuckDB, pytest and Ruff were not installed in the packaging
environment; real integration tests and the end-to-end smoke must be executed
on the project machine.
