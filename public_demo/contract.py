"""Strict public snapshot contract, shared by exporter and read-only API."""

import itertools
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROFILES = ("warm", "cold", "unseen")
MAX_RESULTS = 20
ProfileName = Literal["warm", "cold", "unseen"]
RankingScore = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class PublicModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bundle_version: str = Field(min_length=1, max_length=32)
    training_rows: Literal[25600164]
    catalog_movies: Literal[50977]
    predictors: Literal[64]
    candidate_budget: Literal[200]
    retrieval_policy: Literal["rrf_dot_popularity_cosine"]
    ranking_policy: Literal["retrieval_ranker_all_users_a25"]
    retrieval_weight: Literal[0.75]
    ranker_weight: Literal[0.25]
    query_timestamp: Literal[1538551306]


class PublicMovie(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: int = Field(ge=1, le=MAX_RESULTS, strict=True)
    title: str = Field(min_length=1, max_length=500)
    genres: str = Field(max_length=500)
    retrieval_rank: int = Field(ge=1, le=200, strict=True)
    score: RankingScore


class PublicProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    profile: ProfileName
    personalized: bool
    candidate_count: Literal[200]
    recommendations: tuple[PublicMovie, ...] = Field(
        min_length=MAX_RESULTS, max_length=MAX_RESULTS
    )

    @model_validator(mode="after")
    def validate_inventory(self):
        if self.personalized != (self.profile == "warm"):
            raise ValueError("Unexpected profile routing.")
        if tuple(row.rank for row in self.recommendations) != tuple(
            range(1, MAX_RESULTS + 1)
        ):
            raise ValueError("Noncontiguous recommendation ranks.")
        if len({row.retrieval_rank for row in self.recommendations}) != MAX_RESULTS:
            raise ValueError("Duplicate retrieval ranks.")
        scores = tuple(row.score for row in self.recommendations)
        if any(a < b for a, b in itertools.pairwise(scores)):
            raise ValueError("Scores are not in descending order.")
        return self


class Snapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1]
    mode: Literal["precomputed"]
    source: Literal["verified_local_frozen_api"]
    model: PublicModel
    profiles: tuple[PublicProfile, ...] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def validate_profiles(self):
        if tuple(item.profile for item in self.profiles) != PROFILES:
            raise ValueError("Unexpected profile inventory.")
        return self


def load_snapshot(path: Path, expected_sha256: str) -> Snapshot:
    """Check a digest pinned externally, then validate all public fields."""
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError("Set the trusted snapshot SHA-256.")
    raw = path.read_bytes()
    if len(raw) > 128 * 1024:
        raise ValueError("Snapshot exceeds the public export size limit.")
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Snapshot SHA-256 differs from the configured pin.")
    return Snapshot.model_validate_json(raw)
