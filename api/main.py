"""RecommendIQ v1 HTTP API over the verified portable inference bundle.

The engine is opened, called, and closed on one dedicated worker thread. Busy
requests are rejected rather than building an unbounded inference queue. The
service uses a required bundle digest pin and optional API-key protection.
Unauthenticated mode is intended only for loopback development.
"""

import asyncio
import json
import logging
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from threading import BoundedSemaphore
from time import perf_counter
from typing import Annotated, Any
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.schemas import (
    CANDIDATE_BUDGET,
    FEATURE_COUNT,
    RANKING_POLICY,
    RETRIEVAL_POLICY,
    ModelInfo,
    MovieRecommendation,
    RecommendationRequest,
    RecommendationResponse,
)
from api.settings import APISettings

LOGGER = logging.getLogger("uvicorn.error.recommendiq")
API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
SERVICE_VERSION = "1.0.0"


def default_engine_factory(bundle_directory, expected_manifest_sha256):
    """Import the heavy model stack only at application startup."""
    from src.models.portable_inference import PortableRecommendationEngine

    return PortableRecommendationEngine.open(bundle_directory, expected_manifest_sha256)


def model_info(engine, settings):
    provenance = engine.provenance
    if (
        provenance.get("portable") is not True
        or provenance.get("bundle_manifest_sha256") != settings.bundle_manifest_sha256
    ):
        raise ValueError("Serving engine is not the pinned portable bundle.")
    return ModelInfo(
        bundle_version=provenance["bundle_version"],
        bundle_manifest_sha256=provenance["bundle_manifest_sha256"],
        training_rows=provenance["training_rows"],
        training_catalog_movies=provenance["training_catalog_movies"],
        train_max_timestamp=provenance["train_max_timestamp"],
        query_timestamp=provenance["train_max_timestamp"] + 1,
        predictor_count=FEATURE_COUNT,
        candidate_budget=CANDIDATE_BUDGET,
        retrieval_policy=RETRIEVAL_POLICY,
        ranking_policy=RANKING_POLICY,
        retrieval_weight=0.75,
        ranker_weight=0.25,
        score_semantics="within-query ranking score, not a probability or predicted rating",
        maximum_concurrent_inferences=1,
    )


@dataclass
class Runtime:
    engine: Any
    executor: ThreadPoolExecutor
    settings: APISettings
    info: ModelInfo
    slot: BoundedSemaphore = field(default_factory=lambda: BoundedSemaphore(1))

    def release(self, future):
        """Release only when the underlying worker completes, even if a client disconnects."""
        self.slot.release()
        if not future.cancelled():
            # Retrieve any unobserved exception when a disconnected client
            # no longer awaits the result; the route logs normal failures.
            future.exception()

    async def recommend(self, user_id, top_k):
        if not self.slot.acquire(blocking=False):
            raise HTTPException(
                status_code=503,
                detail="Recommendation engine is busy. Retry shortly.",
                headers={"Retry-After": "1"},
            )
        try:
            future = asyncio.get_running_loop().run_in_executor(
                self.executor, self.engine.recommend, user_id, top_k
            )
        except BaseException:
            self.slot.release()
            raise
        future.add_done_callback(self.release)
        return await asyncio.shield(future)


def runtime_for(request):
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(
            status_code=503, detail="Recommendation engine is not ready."
        )
    return runtime


async def authorized_runtime(
    request: Request,
    supplied_key: Annotated[str | None, Security(API_KEY_HEADER)] = None,
) -> Runtime:
    runtime = runtime_for(request)
    configured = runtime.settings.api_key
    if configured is not None and (
        supplied_key is None
        or not secrets.compare_digest(
            configured.encode("utf-8"), supplied_key.encode("utf-8")
        )
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")
    return runtime


def build_response(result, payload, info, request_id):
    """Verify the engine output contract before returning a public response."""
    if (
        result.user_id != payload.user_id
        or result.requested_top_k != payload.top_k
        or result.candidate_count < 0
        or result.candidate_count > CANDIDATE_BUDGET
        or len(result.recommendations) != min(payload.top_k, result.candidate_count)
        or result.query_timestamp != info.query_timestamp
        or result.retrieval_policy != info.retrieval_policy
        or result.ranking_policy != info.ranking_policy
        or (result.user_is_cold and result.retrieval_personalized)
    ):
        raise ValueError(
            "Recommendation output does not match the frozen API contract."
        )
    items = [
        MovieRecommendation(
            movie_id=item.movie_id,
            title=item.title,
            genres=item.genres,
            rank=item.rank,
            retrieval_rank=item.retrieval_rank,
            score=item.score,
        )
        for item in result.recommendations
    ]
    if (
        len({item.movie_id for item in items}) != len(items)
        or [item.rank for item in items] != list(range(1, len(items) + 1))
        or len({item.retrieval_rank for item in items}) != len(items)
        or any(item.retrieval_rank > result.candidate_count for item in items)
    ):
        raise ValueError("Recommendation ranks or candidate IDs are inconsistent.")
    return RecommendationResponse(
        request_id=request_id,
        user_id=result.user_id,
        requested_top_k=payload.top_k,
        candidate_count=result.candidate_count,
        returned_count=len(items),
        user_is_cold=result.user_is_cold,
        retrieval_personalized=result.retrieval_personalized,
        retrieval_policy=result.retrieval_policy,
        ranking_policy=result.ranking_policy,
        query_timestamp=result.query_timestamp,
        bundle_version=info.bundle_version,
        recommendations=items,
        inference_ms=result.elapsed_ms,
    )


def create_app(
    settings: APISettings | None = None, engine_factory=default_engine_factory
):
    """Create an app with a replaceable engine factory for isolated HTTP testing."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        actual = settings if settings is not None else APISettings.from_env()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recommendiq")
        loop = asyncio.get_running_loop()
        engine = None
        try:
            engine = await loop.run_in_executor(
                executor,
                engine_factory,
                actual.bundle_directory,
                actual.bundle_manifest_sha256,
            )
            info = model_info(engine, actual)
            application.state.runtime = Runtime(engine, executor, actual, info)
            if actual.api_key is None:
                LOGGER.warning("API key not configured; use loopback development only.")
            LOGGER.info(
                "Verified bundle ready: version=%s manifest_sha256=%s",
                info.bundle_version,
                info.bundle_manifest_sha256,
            )
            yield
        finally:
            application.state.runtime = None
            try:
                if engine is not None:
                    await loop.run_in_executor(executor, engine.close)
            finally:
                executor.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(
        title="RecommendIQ API",
        description="Frozen, portable MovieLens recommendation service.",
        version=SERVICE_VERSION,
        lifespan=lifespan,
    )
    app.state.runtime = None

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        started = perf_counter()
        request_id = str(uuid4())
        request.state.request_id = request_id
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            response.headers["Cache-Control"] = "no-store"
            return response
        finally:
            route = request.scope.get("route")
            # Use only registered route templates, never arbitrary URL/body
            # content, credentials, user IDs or raw model inputs.
            LOGGER.info(
                "%s",
                json.dumps(
                    {
                        "event": "http_request",
                        "request_id": request_id,
                        "method": request.method,
                        "route": getattr(route, "path", "unmatched"),
                        "status": status_code,
                        "duration_ms": round((perf_counter() - started) * 1000, 3),
                    }
                ),
            )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, _exception):
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Invalid request. See the API schema.",
                "request_id": request.state.request_id,
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request, exception):
        return JSONResponse(
            status_code=exception.status_code,
            content={
                "detail": exception.detail,
                "request_id": request.state.request_id,
            },
            headers=exception.headers,
        )

    @app.get("/", tags=["service"])
    async def root():
        return {"service": "RecommendIQ", "version": SERVICE_VERSION, "docs": "/docs"}

    @app.get("/health/live", tags=["service"])
    async def liveness():
        return {"status": "alive"}

    @app.get("/health/ready", tags=["service"])
    async def readiness(request: Request):
        runtime = runtime_for(request)
        return {"status": "ready", "bundle_version": runtime.info.bundle_version}

    @app.get("/v1/model", response_model=ModelInfo, tags=["model"])
    async def model_metadata(runtime: Annotated[Runtime, Depends(authorized_runtime)]):
        return runtime.info

    @app.post(
        "/v1/recommendations",
        response_model=RecommendationResponse,
        tags=["recommendations"],
    )
    async def recommendations(
        payload: RecommendationRequest,
        request: Request,
        runtime: Annotated[Runtime, Depends(authorized_runtime)],
    ):
        try:
            result = await runtime.recommend(payload.user_id, payload.top_k)
            response = build_response(
                result, payload, runtime.info, request.state.request_id
            )
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            # Exception messages from model/SQL internals may contain local paths
            # or data. Retain the class and correlation ID, not raw exception text.
            LOGGER.error(
                "inference_failed request_id=%s error_type=%s",
                request.state.request_id,
                type(exc).__name__,
            )
            raise HTTPException(
                status_code=500, detail="Recommendation inference failed."
            ) from None
        return response

    return app


app = create_app()
