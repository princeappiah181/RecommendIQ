"""Typed, versioned HTTP request and response contracts."""

from pydantic import BaseModel, ConfigDict, Field

MAX_USER_ID = 2**31 - 1
CANDIDATE_BUDGET = 200
FEATURE_COUNT = 64
RETRIEVAL_POLICY = "rrf_dot_popularity_cosine"
RANKING_POLICY = "retrieval_ranker_all_users_a25"


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: int = Field(strict=True, ge=1, le=MAX_USER_ID)
    top_k: int = Field(default=10, strict=True, ge=1, le=CANDIDATE_BUDGET)


class MovieRecommendation(BaseModel):
    movie_id: int = Field(gt=0)
    title: str
    genres: str
    rank: int = Field(ge=1, le=CANDIDATE_BUDGET)
    retrieval_rank: int = Field(ge=1, le=CANDIDATE_BUDGET)
    score: float = Field(ge=0, le=1, allow_inf_nan=False)


class RecommendationResponse(BaseModel):
    request_id: str
    user_id: int
    requested_top_k: int
    candidate_count: int = Field(ge=0, le=CANDIDATE_BUDGET)
    returned_count: int = Field(ge=0, le=CANDIDATE_BUDGET)
    user_is_cold: bool
    retrieval_personalized: bool
    retrieval_policy: str
    ranking_policy: str
    query_timestamp: int
    bundle_version: str
    recommendations: list[MovieRecommendation]
    inference_ms: float = Field(ge=0, allow_inf_nan=False)


class ModelInfo(BaseModel):
    bundle_version: str
    bundle_manifest_sha256: str
    training_rows: int = Field(gt=0)
    training_catalog_movies: int = Field(gt=0)
    train_max_timestamp: int
    query_timestamp: int
    predictor_count: int
    candidate_budget: int
    retrieval_policy: str
    ranking_policy: str
    retrieval_weight: float
    ranker_weight: float
    score_semantics: str
    maximum_concurrent_inferences: int
