"""Process-local, bounded-cardinality monitoring of the selected FIFO API."""

from bisect import bisect_left
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from itertools import accumulate
from time import perf_counter
from typing import Annotated

from fastapi import Depends, Response

from api.main import Runtime, authorized_runtime, default_engine_factory
from api.queued import QueuedRuntime, create_queued_app

PREFIX = "recommendiq_"
BOUNDS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0)
ROUTES = {
    "/v1/recommendations": "recommendations",
    "/v1/model": "model",
    "/v1/admission": "admission",
    "/health/ready": "readiness",
    "/health/live": "liveness",
}
STATUSES = {200, 401, 403, 404, 405, 422, 429, 500, 503}
CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def sample(name, value, labels=()):
    """Labels originate exclusively from static, bounded internal categories."""
    suffix = ",".join(f'{key}="{item}"' for key, item in labels)
    label_text = "{" + suffix + "}" if labels else ""
    return f"{PREFIX}{name}{label_text} {value}"


def metric_type(name, kind):
    return f"# TYPE {PREFIX}{name} {kind}"


@dataclass
class Histogram:
    """Fixed-memory histogram: count one bucket per observation."""

    counts: list[int] = field(default_factory=lambda: [0] * (len(BOUNDS) + 1))
    total: float = 0.0

    def observe(self, seconds):
        self.counts[bisect_left(BOUNDS, seconds)] += 1
        self.total += seconds

    def samples(self, name, labels=()):
        cumulative = list(accumulate(self.counts))
        lines = [
            sample(name + "_bucket", count, (*labels, ("le", str(bound))))
            for bound, count in zip(BOUNDS, cumulative[:-1], strict=True)
        ]
        lines.append(
            sample(name + "_bucket", cumulative[-1], (*labels, ("le", "+Inf")))
        )
        lines.append(sample(name + "_count", cumulative[-1], labels))
        lines.append(sample(name + "_sum", self.total, labels))
        return lines


class Metrics:
    def __init__(self):
        self.started_at = perf_counter()
        # Ensure common zero-valued series are available immediately.
        pairs = [
            ("recommendations", str(status)) for status in (200, 401, 422, 500, 503)
        ]
        pairs.extend([("readiness", "200"), ("readiness", "503")])
        self.http_counts = Counter(dict.fromkeys(pairs, 0))
        self.http_histograms = {pair: Histogram() for pair in pairs}
        self.wait = Histogram()
        self.worker = {outcome: Histogram() for outcome in ("ok", "error", "cancelled")}

    def observe_http(self, path, status, elapsed):
        route = ROUTES.get(path, "other")
        label = (
            "aborted"
            if status is None
            else str(status)
            if status in STATUSES
            else "other"
        )
        key = (route, label)
        self.http_counts[key] += 1
        if key not in self.http_histograms:
            self.http_histograms[key] = Histogram()
        self.http_histograms[key].observe(elapsed)

    def render(self, admission):
        """Render Prometheus text 0.0.4 without retaining request records."""
        lines = [metric_type("http_requests_total", "counter")]
        for (route, status), count in sorted(self.http_counts.items()):
            lines.append(
                sample(
                    "http_requests_total", count, (("route", route), ("status", status))
                )
            )
        name = "http_request_duration_seconds"
        lines.append(metric_type(name, "histogram"))
        for (route, status), histogram in sorted(self.http_histograms.items()):
            lines.extend(
                histogram.samples(name, (("route", route), ("status", status)))
            )
        lines.append(metric_type("queue_wait_seconds", "histogram"))
        lines.extend(self.wait.samples("queue_wait_seconds"))
        lines.append(metric_type("worker_duration_seconds", "histogram"))
        for outcome, histogram in sorted(self.worker.items()):
            lines.extend(
                histogram.samples("worker_duration_seconds", (("outcome", outcome),))
            )
        gauges = {
            "queue_pending": admission["pending"],
            "queue_peak_pending": admission["peak_pending"],
            "queue_capacity": admission["maximum_pending"],
            "queue_wait_limit_seconds": admission["maximum_queue_wait_seconds"],
            "inference_active": admission["active"],
            "inference_capacity": admission["maximum_concurrent_inferences"],
            "uptime_seconds": perf_counter() - self.started_at,
        }
        counters = {
            "inference_started_total": admission["started"],
            "inference_completed_total": admission["completed"],
            "queue_cancelled_wait_total": admission["cancelled_wait"],
        }
        for kind, mapping in (("gauge", gauges), ("counter", counters)):
            for metric, value in mapping.items():
                lines.extend([metric_type(metric, kind), sample(metric, value)])
        lines.append(metric_type("queue_rejections_total", "counter"))
        for reason in ("full", "timeout"):
            lines.append(
                sample(
                    "queue_rejections_total",
                    admission[f"queue_{reason}"],
                    (("reason", reason),),
                )
            )
        return "\n".join(lines) + "\n"


class HTTPMetricsMiddleware:
    """Observe final body dispatch; no body, path parameter or header is stored."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] == "/metrics":
            await self.app(scope, receive, send)
            return
        metrics = scope["app"].state.telemetry
        path = scope["path"]
        started = perf_counter()
        status = None
        recorded = False

        async def instrumented_send(message):
            nonlocal status, recorded
            if message["type"] == "http.response.start":
                status = message["status"]
            elif (
                message["type"] == "http.response.body"
                and not message.get("more_body", False)
                and not recorded
            ):
                metrics.observe_http(path, status, perf_counter() - started)
                recorded = True
            await send(message)

        try:
            await self.app(scope, receive, instrumented_send)
        finally:
            if not recorded:
                # A response that never reached final body dispatch is not a
                # successful response. This includes unhandled ASGI errors.
                metrics.observe_http(path, None, perf_counter() - started)


class ObservedRuntime(QueuedRuntime):
    """Instrument the existing queue without replacing its admission decisions."""

    def __init__(self, original, metrics):
        super().__init__(original.runtime, original.max_pending, original.max_wait)
        self.metrics = metrics
        self.worker_started = 0.0

    async def acquire(self):
        started = perf_counter()
        await super().acquire()
        self.worker_started = perf_counter()
        self.metrics.wait.observe(self.worker_started - started)

    def release(self, future):
        outcome = (
            "cancelled"
            if future.cancelled()
            else "error"
            if future.exception() is not None
            else "ok"
        )
        try:
            self.metrics.worker[outcome].observe(perf_counter() - self.worker_started)
        finally:
            super().release(future)


def create_monitored_app(settings=None, engine_factory=default_engine_factory):
    """Reuse frozen-model verification, queue scheduling and HTTP contract."""
    application = create_queued_app(settings, engine_factory)
    application.state.telemetry = Metrics()
    queued_lifespan = application.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app):
        async with queued_lifespan(app):
            original = app.state.runtime
            app.state.telemetry = Metrics()
            app.state.runtime = ObservedRuntime(original, app.state.telemetry)
            try:
                yield
            finally:
                app.state.runtime = original

    application.router.lifespan_context = lifespan
    application.add_middleware(HTTPMetricsMiddleware)

    @application.get("/metrics", tags=["monitoring"], include_in_schema=False)
    async def scrape(runtime: Annotated[Runtime, Depends(authorized_runtime)]):
        return Response(
            runtime.metrics.render(runtime.snapshot()),
            headers={"Content-Type": CONTENT_TYPE},
        )

    return application


app = create_monitored_app()
