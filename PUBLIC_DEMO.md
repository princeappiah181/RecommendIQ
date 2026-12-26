# RecommendIQ — Free public portfolio deployment

This is an **additive presentation-only deployment** of the completed
RecommendIQ project. All training, evaluation, full-model inference,
Docker Compose monitoring, and previous evidence remain unchanged.

The public Streamlit page talks to a small read-only FastAPI service on
container loopback. One Render web service exposes only Streamlit.
The API serves three verified, precomputed top-20 examples from the
real frozen recommendation policy. It never instantiates a ranker,
runs SVD, accesses histories, or receives arbitrary user IDs.
All recommendation scores/ranks originate from the local engine.
The public page clearly labels the lookup latency as saved-result API
time, never live model inference.

No live snapshot is included in this package. Synthetic test fixtures are
not serving data. Generate your own snapshot from the already verified
Phase 9F.2B local deployment before pushing to GitHub.

## 1. Install additive files

From the existing project root:

```bash
cd ~/Projects/RecommendIQ
unzip -n ~/Downloads/RecommendIQ_public_demo.zip
uv run ruff check --fix public_demo scripts/export_public_demo.py tests/test_public_demo.py
uv run ruff format public_demo scripts/export_public_demo.py tests/test_public_demo.py
uv run ruff check .
uv run python -m pytest tests/test_public_demo.py -q
```

The package has ten isolated tests (schema, fixed profiles, prefix consistency,
invalid requests, private-field rejection, fingerprint verification and
repeat/prefix export checks). Those passed during preparation using the
original saved API/client contracts and synthetic responses. Real snapshot
generation, Streamlit rendering, the Docker build, the full repository test
suite and Render deployment still require validation on your machine/cloud.

## 2. Create the genuine public output snapshot

Your existing local Docker API must be running on 127.0.0.1:18000
(or use --api-url with your trusted local port). Keep its existing API key
in the shell if authentication is enabled. Never paste a key into chat.

```bash
curl -fsS http://127.0.0.1:18000/health/ready

export RECOMMENDIQ_BUNDLE_SHA256=d744f09cc9d355e1a66e477167c1676d8f7ec1948f9c5c7bd0a115ee342096bc

uv run python -m scripts.export_public_demo \
  --api-url http://127.0.0.1:18000
```

The script validates the original model contract and independently requests
20, 20, and 10 recommendations per approved warm/cold/unseen example.
The repeated top-20 and top-10 prefix must match exactly. It checks that
each contains the expected candidate budget and routing, then serializes
only the allowlisted public movie titles, genres, ranks, ranking scores and
aggregate model metadata. The saved JSON contains no original user IDs,
movie IDs, request IDs, features, history, raw ranker score, or measured
inference time. The original anonymized demonstration IDs are already in
the local dashboard and fixed in the export script; they are not exposed
as selectable input in the public UI.

Review `public_demo/snapshot.json` yourself before staging. It must be an
approved noncommercial public output-only demonstration. A digest is printed
on success; use that digest as the external pin. If the snapshot already
exists the exporter refuses to overwrite it. Keep the full serving bundle,
model artifacts, raw data, environment files and credentials out of Git.

Set the public snapshot pin from the validated local bytes:

```bash
export RECOMMENDIQ_PUBLIC_SNAPSHOT_SHA256="$(shasum -a 256 public_demo/snapshot.json | awk '{print $1}')"
printf '%s\n' "$RECOMMENDIQ_PUBLIC_SNAPSHOT_SHA256"
```

Only the snapshot SHA-256 is needed in Render, not the private bundle
digest, local API key, Grafana password, or original model files.

## 3. Lock and build the small deployment separately

Generate a dedicated dependency lock using your Mac's uv. The root
project and full dashboard lock files are not modified.

```bash
uv lock --project public_demo
docker build -f deploy/Dockerfile.public-demo \
    -t recommendiq-public-demo:local .
docker run -d --rm --name recommendiq-public-demo-local \
    --memory=512m \
    -p 127.0.0.1:18601:10000 \
    -e RECOMMENDIQ_PUBLIC_SNAPSHOT_SHA256 \
    recommendiq-public-demo:local
docker logs recommendiq-public-demo-local
```

Open http://127.0.0.1:18601 and explore all three profiles with both 10 and
20 results. Confirm the banner clearly states that results are precomputed.
The Dockerfile's dedicated context allowlist excludes the full data,
models, logs, secrets, existing API and training sources. It installs a
small separate web-only environment; it does not install the original ML
packages. The API validates the external snapshot digest at startup, and
the launcher starts the public UI only after the loopback API is ready.

Check readiness and container memory after interacting with the UI:

```bash
curl -fsS http://127.0.0.1:18601/_stcore/health
docker stats --no-stream recommendiq-public-demo-local
docker stop recommendiq-public-demo-local
```

The 512 MiB local hard limit is a useful check, not a guarantee of Render
memory limits, startup timing or concurrent traffic performance.

## 4. Commit only the public demo files

```bash
git add PUBLIC_DEMO.md render.public-demo.yaml \
    public_demo/__init__.py public_demo/contract.py public_demo/api.py \
    public_demo/app.py public_demo/launch.py public_demo/pyproject.toml \
    public_demo/uv.lock public_demo/snapshot.json \
    deploy/Dockerfile.public-demo deploy/Dockerfile.public-demo.dockerignore \
    scripts/export_public_demo.py tests/test_public_demo.py
git diff --cached --stat
git status --short
git commit -m "Add isolated output-only public recommendation portfolio demo"
git push origin main
```

Check the staged inventory before committing. It should not contain the
serving database, embeddings, joblib, Parquet, credentials or other
generated user-level materials. Inspect the small public JSON. The
snapshot checksum is for content integrity, not credential authentication.

## 5. Deploy one FREE Render service

Use https://dashboard.render.com. Sign in and connect your GitHub account
to Render if necessary. Choose **New → Blueprint**, select
`princeappiah181/RecommendIQ` and branch `main`. Set the custom Blueprint
path to `render.public-demo.yaml`. Add a unique Blueprint name if prompted.

The provided Blueprint creates exactly **one Docker web service** on
the free compute plan, with no databases/disks/paid resource and with
automatic deployment disabled. At the environment variable prompt,
enter the `RECOMMENDIQ_PUBLIC_SNAPSHOT_SHA256` value from Step 2.
Review the plan: confirm free plan, no additional resources, then deploy.
If a name is unavailable, rename the service in the YAML before applying.

Alternatively, create a **Web Service** manually with these settings:

| Render field | Value |
|---|---|
| Repository | princeappiah181/RecommendIQ |
| Branch | main |
| Name | recommendiq-public-demo (or available name) |
| Language | Docker |
| Root directory | Leave empty (repository root) |
| Dockerfile path | ./deploy/Dockerfile.public-demo |
| Docker build context | . |
| Docker command | Leave blank (use Dockerfile CMD) |
| Instance type | Free |
| Health check path | /_stcore/health |
| Auto-deploy | Off |
| Environment variable | RECOMMENDIQ_PUBLIC_SNAPSHOT_SHA256 = printed digest |

Do not create both a manual service and a Blueprint for this demo.
Do not add disks, private services or upgrades. Render supplies the PORT
environment variable: Streamlit listens on that port on 0.0.0.0;
FastAPI listens on 127.0.0.1:8000 inside the container only. After deployment
wait until the service is live. Use the actual URL shown in Render's service
overview instead of assuming a domain name.

Free instances can spin down after inactivity and may take time to wake.
Workspace free-instance-hour, bandwidth and build-minute limits apply.
Review billing/limits, keep only one service, and monitor usage. Do not
use any paid plan without deciding to pay for it.

## 6. Verify before sharing

- Open the assigned public HTTPS URL in an incognito/private window.
- All three profiles and top-K controls work without authentication.
- The page displays the precomputed-output qualification.
- There is no arbitrary ID input, credential prompt, raw history, or live-model
  inference claim.
- The Model & results tab shows the fixed offline results (not cloud latency).
- The root GitHub README is unchanged until the public URL is verified.

After success, add a link to the README and label it something like
**Live portfolio demo (precomputed model outputs)**. The full system remains
the separate local deployment with frozen inference and observability.

## Dataset and hosting notes

The public demo displays limited movie recommendations generated using
MovieLens 32M, referenced in the UI with citation and usage terms:
https://files.grouplens.org/datasets/movielens/ml-32m-README.html .
Use the demo for a noncommercial portfolio/educational purpose; do not
imply GroupLens endorsement. The original data and derived user-history
bundle are deliberately not uploaded. Seek GroupLens clarification before
broader redistribution or commercial use. Hosting free services does not
change the dataset license. Review your approved output before publishing.

Render references:
- https://render.com/docs/free
- https://render.com/docs/docker
- https://render.com/docs/blueprint-spec
- https://render.com/docs/infrastructure-as-code
