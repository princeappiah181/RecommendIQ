# RecommendIQ — live Streamlit portfolio extension

This is additive. Do not change or remove your current Render deployment,
local API, monitoring, existing test evaluation, or frozen serving bundle.

## What actually runs live?

The app uses the verified trained XGBoost ranker in its native format, the
original SVD item vectors, catalog/popularity statistics, the original 64
predictor builders and the selected 75% retrieval / 25% ranker blend.
Every submitted request retrieves 200 eligible candidates, computes features
and calls the ranker. A no-preferences request reproduces the original
cold-start top 20. Visitors may choose up to twelve favorite movies, which are
excluded from recommendations. Their positive binary profile is projected
into the frozen SVD basis (sum of item vectors), and historical and affinity
features are computed from ephemeral hypothetical 5-star ratings one day
before the frozen query timestamp. The original benchmark did not evaluate
this new-user fold-in adapter; do not claim the same held-out metrics for it.

The public app has no arbitrary historical user-ID entry, user embeddings,
user history records, training Parquet, validation/test interactions, or
model fitting. A new DuckDB contains only movie/global aggregates, movie
metadata and a genre bridge. A checksum-pinned native model and item factors
are used; no public joblib deserialization. Visitor selections are not written
to persistent storage by this application. They are held in the request/session.
The lock serializes inference and the query DB limits threads and memory.
These measures minimize historical individual data exposure; movie aggregates
and model factors are still derived from the source dataset and are not
a formal anonymization or differential-privacy guarantee.

## 1. Install, lint, test

From your existing project root:

```bash
cd ~/Projects/RecommendIQ
unzip -n ~/Downloads/RecommendIQ_live_streamlit.zip
uv run ruff check --fix live_demo scripts/build_live_demo.py tests/test_live_demo.py
uv run ruff format live_demo scripts/build_live_demo.py tests/test_live_demo.py
uv run ruff check .
uv run python -m pytest tests/test_live_demo.py -q
```

Preparation checks: 11 synthetic integration tests passed in a Linux QA
copy assembled from your earlier code packages (a small SQL-quoting helper
stood in for the unavailable ingest module). This included real XGBoost
prediction, native-format cold parity versus the portable engine, changing
favorites, exclusions, deterministic prefixes, input and artifact guards,
and no persistent user rows. Streamlit AppTest also successfully submitted
a synthetic profile and showed ten movies from 200 scored candidates.
The full trained MovieLens bundle on your Mac, actual repository revisions,
aggregate data rights, and Community Cloud capacity remain to be validated.

## 2. Build the compact bundle from the original frozen model

```bash
export RECOMMENDIQ_BUNDLE_SHA256=d744f09cc9d355e1a66e477167c1676d8f7ec1948f9c5c7bd0a115ee342096bc

uv run python -m scripts.build_live_demo
```

The builder checks the existing immutable source manifest and payloads,
constructs a fresh movie-only database, writes the item-only arrays and
native booster, and verifies all files. It compares the complete returned
top twenty, including raw ranker scores and ranking scores, against the
original cold-start policy with the fixed candidate budget of 200. It runs a
synthetic personalized profile smoke and verifies prefix consistency and
favorite exclusions. It only publishes the new directory after these gates
pass. The original source is never modified. If a previous bundle exists the
builder refuses to overwrite it.

The default output directory is `models/serving/recommendiq_live_v1`.
Keep that out of the existing public Git repository. Verify it is ignored:

```bash
git check-ignore models/serving/recommendiq_live_v1/manifest.json
```

Only proceed if the build report says passed. If it fails, do not edit the
digest or comparison to make it pass; diagnose the error first.

## 3. Test actual live inference locally first

```bash
export RECOMMENDIQ_LIVE_SHA256="$(shasum -a 256 models/serving/recommendiq_live_v1/manifest.json | awk '{print $1}')"

uv run --with 'streamlit==1.69.0' python -m streamlit run live_demo/app.py \
    --server.address 127.0.0.1 \
    --server.port 8502 \
    --browser.gatherUsageStats false
```

Visit http://127.0.0.1:8502. Submit an empty profile, then choose some
favorite movies and submit again. Verify that the recommendations change
and the candidate count is 200. Try a different profile and repeat the same
profile. The live engine time includes actual scoring, not a JSON lookup.
Close the server with Ctrl+C when finished.

## 4. Deployment preparation (only after successful local testing)

Review the exact [MovieLens 32M usage license](https://files.grouplens.org/datasets/movielens/ml-32m-README.html).
Keep the demo noncommercial, acknowledge the dataset and its authors, and
carry the original license conditions forward. The README permits
redistribution of transformations subject to the same conditions, and
requires permission for commercial or revenue-bearing uses. Confirm that
your intended hosted portfolio use and artifact distribution are permitted;
contact grouplens-info@umn.edu if uncertain. A private repository protects
against directly offering artifact downloads to the public; it does not
replace licensing review. Include the original dataset README/usage license
from your local dataset download in the private deployment repository. Never
upload the original portable bundle or rating histories.

Commit ONLY code to the existing public repository:

```bash
git add LIVE_STREAMLIT.md live_demo scripts/build_live_demo.py tests/test_live_demo.py
git diff --cached --stat
git commit -m "Add live Streamlit recommendation demo with item-only inference"
git push origin main
```

For the actual Streamlit app, use a **separate private GitHub repository**
(for example RecommendIQ-Live). This keeps the compact derived bundle out of
the original public source repository. You can subsequently make the app
(not its repository) public in Streamlit Community Cloud.

Create a fresh local staging directory from your committed sources:

```bash
cd ~/Projects/RecommendIQ
dest="$HOME/Projects/RecommendIQ-Live"
mkdir "$dest" && \
    git archive HEAD src live_demo | tar -x -C "$dest"
```

If that destination already exists, STOP and choose a fresh destination.
In the next commands execute only after the archive succeeds.

```bash
mkdir -p "$dest/models/serving"
cp -R models/serving/recommendiq_live_v1 "$dest/models/serving/"
cp "$dest/live_demo/packages.txt" "$dest/packages.txt"
find "$dest/models/serving" -type f -print
```

Check the precise bundle inventory (catalog.duckdb, catalog.npz,
item_factors.npz, ranker.ubj, manifest.json). Check file sizes and
verify each is below GitHub's individual-file size limit. Copy the original
MovieLens license README (not a dataset archive or raw rating files) into
the deployment root as `MOVIELENS_LICENSE.txt`. Inspect all staged files.
Create a new private repository in GitHub; do not choose public. If
publishing the trained artifacts is not permitted, stop at local testing.

In the fresh checkout:

```bash
cd "$dest"
printf '__pycache__/\n*.pyc\n.venv/\n.streamlit/secrets.toml\n.env\n' > .gitignore
git init -b main
git add .gitignore src live_demo packages.txt MOVIELENS_LICENSE.txt models/serving/recommendiq_live_v1
git diff --cached --stat
git commit -m "Prepare live Streamlit portfolio deployment"
git remote add origin https://github.com/princeappiah181/RecommendIQ-Live.git
git push -u origin main
```

Confirm the remote URL corresponds to the new **private** repository and
that GitHub has not exposed its artifacts publicly.

## 5. Streamlit Community Cloud

On https://share.streamlit.io, connect your GitHub account and authorize
the new private repository. Create the app with:

- Repository: `princeappiah181/RecommendIQ-Live`
- Branch: `main`
- Main file path: `live_demo/app.py`
- App URL: choose an available address (e.g. recommendiq-live).
- Advanced settings: Python **3.12**.
- Secrets: set only the new bundle's trusted SHA-256 in TOML, using the value
  printed by the builder (not the original 247.5 MiB bundle pin).

```toml
RECOMMENDIQ_LIVE_SHA256 = "paste-the-new-bundle-manifest-sha256-here"
```

The entrypoint directory contains a dedicated requirements file, and the
staging root contains packages.txt with libgomp1. Deploy initially with
private visibility. Check that both empty and favorite-based requests
actually execute, verify 200 candidates, and check error logs, latency
and memory/resource usage. The free plan's capacity is not guaranteed;
if throttling or out-of-memory occurs, leave the app private and investigate.
Once license/visibility and runtime checks are satisfied, use app sharing
settings to make the Streamlit app public while leaving GitHub private.
Test from an incognito browser before adding the URL to your README.

Official documentation:
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app
- https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app

## Qualification

This is an interactive demonstration of actual inference using your
trained models and visitor-selected hypothetical profiles, not a production
service with authenticated real user accounts. It does not update profiles
or refit the model, and its historical catalog remains frozen. The new-user
adapter has not been separately evaluated on real held-out users.
