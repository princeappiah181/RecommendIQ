"""Opt-in bounded FIFO admission for the unchanged single-worker API."""

import asyncio
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Annotated

from fastapi import Depends, HTTPException

from api.main import Runtime, authorized_runtime, create_app, default_engine_factory

MAX_PENDING = 7
MAX_WAIT_SECONDS = 1.0
BUSY_DETAIL = "Recommendation engine is busy. Retry shortly."


def busy_error():
    return HTTPException(
        status_code=503, detail=BUSY_DETAIL, headers={"Retry-After": "1"}
    )


class QueuedRuntime:
    """All admission state belongs to the ASGI loop, not the engine thread.

    A FIFO asyncio lock stays held until the original worker future completes.
    Only waiting requests have a deadline; an executing query is never
    abandoned or run concurrently with a subsequent query.
    """

    def __init__(self, runtime, max_pending=MAX_PENDING, max_wait=MAX_WAIT_SECONDS):
        if not 1 <= max_pending <= MAX_PENDING or not 0 < max_wait <= MAX_WAIT_SECONDS:
            raise ValueError("Invalid bounded admission configuration.")
        self.runtime = runtime
        self.settings = runtime.settings
        self.info = runtime.info
        self.max_pending = max_pending
        self.max_wait = max_wait
        self.lock = asyncio.Lock()
        self.pending = 0
        self.peak_pending = 0
        self.active = 0
        self.started = 0
        self.completed = 0
        self.queue_full = 0
        self.queue_timeout = 0
        self.cancelled_wait = 0

    def snapshot(self):
        return {
            "mode": "bounded_fifo",
            "maximum_concurrent_inferences": 1,
            "maximum_pending": self.max_pending,
            "maximum_queue_wait_seconds": self.max_wait,
            "pending": self.pending,
            "peak_pending": self.peak_pending,
            "active": self.active,
            "started": self.started,
            "completed": self.completed,
            "queue_full": self.queue_full,
            "queue_timeout": self.queue_timeout,
            "cancelled_wait": self.cancelled_wait,
        }

    async def acquire(self):
        # A released lock can still have an existing FIFO waiter. Respect
        # that waiter even during the brief event-loop handoff.
        if not self.lock.locked() and not self.pending:
            await self.lock.acquire()
            return
        if self.pending >= self.max_pending:
            self.queue_full += 1
            raise busy_error()
        self.pending += 1
        self.peak_pending = max(self.peak_pending, self.pending)
        deadline = perf_counter() + self.max_wait
        try:
            try:
                async with asyncio.timeout(self.max_wait):
                    await self.lock.acquire()
            except TimeoutError:
                self.queue_timeout += 1
                raise busy_error() from None
            # Even a delayed event loop must not start expired queued work.
            if perf_counter() >= deadline:
                self.lock.release()
                self.queue_timeout += 1
                raise busy_error()
        except asyncio.CancelledError:
            self.cancelled_wait += 1
            raise
        finally:
            self.pending -= 1

    def release(self, future):
        self.active = 0
        self.completed += 1
        self.lock.release()
        if not future.cancelled():
            # Consume an exception even if the HTTP task was cancelled.
            future.exception()

    async def recommend(self, user_id, top_k):
        await self.acquire()
        try:
            future = asyncio.get_running_loop().run_in_executor(
                self.runtime.executor, self.runtime.engine.recommend, user_id, top_k
            )
        except BaseException:
            self.lock.release()
            raise
        self.active = 1
        self.started += 1
        future.add_done_callback(self.release)
        return await asyncio.shield(future)


def create_queued_app(settings=None, engine_factory=default_engine_factory):
    """Compose the original API lifespan with a different admission runtime.

    Startup, authorization, response validation, logging, worker ownership
    and model verification remain in api.main. No monkeypatching is required.
    """
    application = create_app(settings, engine_factory)
    base_lifespan = application.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app):
        async with base_lifespan(app):
            original = app.state.runtime
            app.state.runtime = QueuedRuntime(original)
            try:
                yield
            finally:
                app.state.runtime = original

    application.router.lifespan_context = lifespan

    @application.get("/v1/admission", tags=["service"])
    async def admission(runtime: Annotated[Runtime, Depends(authorized_runtime)]):
        return runtime.snapshot()

    return application


app = create_queued_app()
