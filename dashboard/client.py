"""Local-only HTTP client for the frozen RecommendIQ service.

No training data, model artifacts, database connections or model imports.
"""

import os
import re
from dataclasses import dataclass, field
from time import perf_counter
from urllib.parse import urlsplit

import httpx
from pydantic import ValidationError

from api.schemas import (
    CANDIDATE_BUDGET,
    FEATURE_COUNT,
    RANKING_POLICY,
    RETRIEVAL_POLICY,
    ModelInfo,
    RecommendationRequest,
    RecommendationResponse,
)


class DashboardError(RuntimeError):
    """A fixed, safe error message suitable for the interface."""


@dataclass(frozen=True)
class DashboardSettings:
    base_url: str
    bundle_sha256: str
    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self):
        parsed = urlsplit(self.base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path not in {"", "/"}
        ):
            raise ValueError("Dashboard API URL must be a loopback HTTP(S) address.")
        if parsed.port is not None and not 1 <= parsed.port <= 65535:
            raise ValueError("Dashboard API port is invalid.")
        if not re.fullmatch(r"[0-9a-f]{64}", self.bundle_sha256):
            raise ValueError("A trusted RECOMMENDIQ_BUNDLE_SHA256 is required.")
        if self.api_key is not None and (
            len(self.api_key) < 16 or self.api_key.strip() != self.api_key
        ):
            raise ValueError("Configured API key does not meet service requirements.")

    @classmethod
    def from_env(cls):
        return cls(
            base_url=os.environ.get("RECOMMENDIQ_API_URL", "http://127.0.0.1:8000"),
            bundle_sha256=os.environ.get("RECOMMENDIQ_BUNDLE_SHA256", ""),
            api_key=os.environ.get("RECOMMENDIQ_API_KEY") or None,
        )


@dataclass(frozen=True)
class TimedResult:
    response: RecommendationResponse
    http_ms: float
    bundle_sha256: str


class RecommendIQClient:
    """Verify the live model contract before requesting recommendations."""

    def __init__(self, settings, *, transport=None):
        self.settings = settings
        headers = {"Accept": "application/json"}
        if settings.api_key is not None:
            headers["X-API-Key"] = settings.api_key
        self._http = httpx.Client(
            base_url=settings.base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(30.0, connect=3.0),
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self._http.close()

    def _request(self, method, path, **kwargs):
        started = perf_counter()
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.TimeoutException:
            raise DashboardError(
                "The recommendation service timed out. Try again."
            ) from None
        except httpx.HTTPError:
            raise DashboardError(
                "Cannot reach the recommendation service. Start the FastAPI server."
            ) from None
        if response.status_code in {401, 403}:
            raise DashboardError(
                "API authorization failed. Check the local configuration."
            )
        if response.status_code == 503:
            raise DashboardError("The service is busy or not ready. Try again shortly.")
        if response.status_code == 422:
            raise DashboardError("The service rejected the submitted request.")
        if response.status_code != 200:
            raise DashboardError("The service returned an unsuccessful response.")
        try:
            payload = response.json()
        except ValueError:
            raise DashboardError(
                "The service returned an invalid JSON response."
            ) from None
        if (
            not isinstance(payload, dict)
            or not response.headers.get("X-Request-ID")
            or response.headers.get("Cache-Control") != "no-store"
            or (
                "request_id" in payload
                and payload["request_id"] != response.headers["X-Request-ID"]
            )
        ):
            raise DashboardError("The service response failed its HTTP contract.")
        return payload, (perf_counter() - started) * 1000

    def verify_model(self):
        ready, _ = self._request("GET", "/health/ready")
        metadata, _ = self._request("GET", "/v1/model")
        try:
            model = ModelInfo.model_validate(metadata)
        except ValidationError:
            raise DashboardError(
                "The service returned invalid model metadata."
            ) from None
        if (
            ready.get("status") != "ready"
            or ready.get("bundle_version") != model.bundle_version
            or model.bundle_manifest_sha256 != self.settings.bundle_sha256
            or model.predictor_count != FEATURE_COUNT
            or model.candidate_budget != CANDIDATE_BUDGET
            or model.retrieval_policy != RETRIEVAL_POLICY
            or model.ranking_policy != RANKING_POLICY
            or model.query_timestamp != model.train_max_timestamp + 1
            or model.retrieval_weight != 0.75
            or model.ranker_weight != 0.25
            or model.maximum_concurrent_inferences != 1
        ):
            raise DashboardError(
                "The live service does not match the trusted model contract."
            )
        return model

    def recommend(self, user_id, top_k, model):
        if model.bundle_manifest_sha256 != self.settings.bundle_sha256:
            raise DashboardError(
                "Verify the trusted service model before requesting results."
            )
        try:
            request = RecommendationRequest(user_id=user_id, top_k=top_k)
        except ValidationError:
            raise DashboardError(
                "Enter a valid positive integer user ID and a result count from 1 to 200."
            ) from None
        payload, elapsed = self._request(
            "POST", "/v1/recommendations", json=request.model_dump()
        )
        try:
            result = RecommendationResponse.model_validate(payload)
        except ValidationError:
            raise DashboardError(
                "The response contains invalid recommendations."
            ) from None
        items = result.recommendations
        if (
            result.user_id != request.user_id
            or result.requested_top_k != request.top_k
            or result.returned_count != len(items)
            or len(items) != min(request.top_k, result.candidate_count)
            or result.bundle_version != model.bundle_version
            or result.query_timestamp != model.query_timestamp
            or result.retrieval_policy != model.retrieval_policy
            or result.ranking_policy != model.ranking_policy
            or (result.user_is_cold and result.retrieval_personalized)
            or len({item.movie_id for item in items}) != len(items)
            or [item.rank for item in items] != list(range(1, len(items) + 1))
            or len({item.retrieval_rank for item in items}) != len(items)
            or any(item.retrieval_rank > result.candidate_count for item in items)
            or "training_seen_movies" in payload
            or any("ranker_score" in item for item in payload["recommendations"])
        ):
            raise DashboardError("Recommendations failed the frozen response contract.")
        return TimedResult(result, elapsed, model.bundle_manifest_sha256)
