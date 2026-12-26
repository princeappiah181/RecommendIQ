"""Loopback-only, read-only FastAPI service for precomputed portfolio examples."""

import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Query

from public_demo.contract import MAX_RESULTS, ProfileName, Snapshot, load_snapshot

SNAPSHOT_PATH = Path(__file__).resolve().parent / "snapshot.json"


def create_app(snapshot: Snapshot) -> FastAPI:
    app = FastAPI(
        title="RecommendIQ public demo",
        description="Read-only, precomputed outputs. No live model inference.",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    profiles = {profile.profile: profile for profile in snapshot.profiles}

    @app.get("/health/ready")
    def ready():
        return {"status": "ready", "mode": "precomputed"}

    @app.get("/v1/model")
    def model():
        return snapshot.model

    @app.get("/v1/recommendations")
    def recommendations(
        profile: ProfileName,
        top_k: Annotated[int, Query(ge=1, le=MAX_RESULTS)] = 10,
    ):
        selected = profiles[profile]
        return {
            "mode": snapshot.mode,
            "profile": selected.profile,
            "personalized": selected.personalized,
            "candidate_count": selected.candidate_count,
            "recommendations": selected.recommendations[:top_k],
        }

    return app


def app_factory() -> FastAPI:
    snapshot = load_snapshot(
        SNAPSHOT_PATH, os.environ.get("RECOMMENDIQ_PUBLIC_SNAPSHOT_SHA256", "")
    )
    return create_app(snapshot)
