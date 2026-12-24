# RecommendIQ — Phase 8D: Local recommendation dashboard

The frozen portable service previously passed all 547 repository tests.
Phase 8C's 16 sequential loopback HTTP reference queries reproduced
3,200 candidate rankings with zero differences in candidate IDs, ranking
and final scores; median elapsed HTTP time was 71.8645 ms (not a remote
or concurrent benchmark).

Phase 8D introduces a private, interactive Streamlit frontend. The frontend
only sends JSON to the Phase 8C API and uses the existing Pydantic contracts
from api/schemas.py. It never opens the serving database, loads model
artifacts, refits a model, or reads training, validation or test interactions.

## Install

Extract from the project root with unzip -n. The existing
dashboard/__init__.py and API files are not overwritten.

The dashboard has a **separate dependency environment** so installing
Streamlit cannot modify the frozen model's pyproject.toml, uv.lock or .venv.
Use the dashboard's own project and retain its generated uv.lock for
reproducibility.

    uv sync --project dashboard --python 3.12

If the dashboard environment conflicts with the main activated environment,
uv may warn that it uses its own .venv; that is expected. Do not use --active
for this command.

    git check-ignore -q dashboard/.venv/pyvenv.cfg || printf '\ndashboard/.venv/\n' >> .gitignore

From the root, confirm imports:

    uv run --project dashboard python -c "import streamlit; from dashboard.client import DashboardSettings; print(streamlit.__version__)"

## Quality checks (existing main environment)

    uv run ruff check --fix dashboard/client.py dashboard/presentation.py dashboard/app.py tests/test_dashboard.py
    uv run ruff format dashboard/client.py dashboard/presentation.py dashboard/app.py tests/test_dashboard.py
    uv run ruff check .
    uv run python -m pytest tests/test_dashboard.py -q
    uv run python -m pytest tests/ -q

Expected 15 frontend-client/presentation tests, 562 full repository tests
if no regressions. These tests use MockTransport and synthetic responses;
they do not require Streamlit or the running API.

## Start local services

Keep the Phase 8C FastAPI server in its original terminal, bound to
127.0.0.1:8000, with one worker and the trusted Phase 8B manifest checksum.
If needed, start it from the project root:

    export RECOMMENDIQ_BUNDLE_SHA256=d744f09cc9d355e1a66e477167c1676d8f7ec1948f9c5c7bd0a115ee342096bc
    uv run uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log

Open a separate terminal at the same project root:

    export RECOMMENDIQ_BUNDLE_SHA256=d744f09cc9d355e1a66e477167c1676d8f7ec1948f9c5c7bd0a115ee342096bc
    export RECOMMENDIQ_API_URL=http://127.0.0.1:8000
    uv run --project dashboard python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false

Open http://127.0.0.1:8501 in your browser.

If the API has an optional RECOMMENDIQ_API_KEY, configure the same key in
the dashboard terminal environment. Do not paste it into the UI, URLs,
Git or logs. The dashboard only permits loopback API endpoints and does not
follow redirects or inherit proxy settings.

## Walkthrough and local acceptance checks

1. Confirm the status indicates a verified bundle v1.0.0.
2. Choose warm user 3799, select 10 movies, submit; check that there are
   10 rows with rank 1 through 10 and a personalized retrieval status.
3. Choose cold user 290, submit; check the popularity-fallback indicator.
4. Choose training-unseen user 200949, submit; check cold-start fallback.
5. Choose custom user ID. Submit at 5 and 10; the first five movie IDs
   and scores should agree for the same query and frozen bundle.
6. Check model information: 25,600,164 training interactions, 50,977
   catalog movies, 64 predictors, 75% retrieval/25% ranker weights.
7. Stop the local API temporarily (Ctrl+C in its terminal). Click
   "Check service again" or submit a new query. The frontend must display
   a sanitized failure, not stale recommendations. Start the API again,
   refresh/check the dashboard and request recommendations.

Each result shows the request user, actual retrieval cohort, candidate
count, final rank, original retrieval rank, relative score and rank
movement. Positive movement means the item moved up relative to its
retrieval position. Scores are not rating predictions or calibrated
probabilities. Per-query HTTP client round-trip and server engine timings
are observations, not a production latency benchmark. The dashboard shows
the timestamp of the frozen model rather than implying today's profiles
or availability.

The result is scoped to the browser's Streamlit session. No global user
result cache is used. On service or contract failure the result is cleared.
The UI is an offline historical demonstration — no new-user registration,
individual authentication, live feedback, posters or external movie
availability services. Public deployment would require per-user authorization,
network and privacy review, rate limiting and local-to-hosted parity checks.

## Commit after acceptance checks

    git status --short
    git add dashboard/app.py dashboard/client.py dashboard/presentation.py \
        dashboard/pyproject.toml dashboard/uv.lock tests/test_dashboard.py PHASE8D.md
    git add .gitignore
    git commit -m "Add isolated Streamlit recommendation dashboard over verified serving API"
    git push origin main

Do not commit either frontend or backend virtual environments, model
artifacts or secrets.

## Packaging checks and limits

15 isolated dashboard client and presentation tests passed with real
httpx MockTransport, Pydantic validation and pandas presentation logic.
Python source compilation passed. Streamlit was unavailable in the
packaging environment, so the live page, browser interactions and
installation of the separate dashboard lock must be verified on the
project machine. Ruff was unavailable during packaging; run the quality
checks above before committing.
