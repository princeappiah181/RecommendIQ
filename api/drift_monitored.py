"""Opt-in drift telemetry over the existing authenticated monitored FIFO API."""

import logging
import math
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from api.main import default_engine_factory
from api.monitored import Metrics, create_monitored_app, metric_type, sample
from src.monitoring.drift import ALERT, COHORTS, SCORE, WARNING
from src.monitoring.live_drift import (
    OUTCOMES,
    LiveDriftMonitor,
    ObservedEngine,
    load_serving_reference,
)

LOGGER = logging.getLogger("uvicorn.error.recommendiq")
REFERENCE_PATH = Path("/drift/reference.json")
STATUSES = ("stable", "warning", "alert")


def make_observed_engine(
    bundle_directory,
    bundle_pin,
    engine_factory,
    reference_path=None,
    reference_pin=None,
    predictors=None,
):
    """Verify the reference before opening the engine on its dedicated thread."""
    path = Path(
        reference_path or os.environ.get("RECOMMENDIQ_DRIFT_REFERENCE", REFERENCE_PATH)
    )
    pin = (
        reference_pin
        if reference_pin is not None
        else os.environ.get("RECOMMENDIQ_DRIFT_REFERENCE_SHA256", "")
    )
    if not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise ValueError("Set the trusted serving drift reference SHA-256.")
    if predictors is None:
        from src.models.dataset import FEATURE_COLUMNS

        predictors = FEATURE_COLUMNS
    predictors = tuple(predictors)
    if len(predictors) != 64 or any(
        not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) for name in predictors
    ):
        raise ValueError("Unexpected drift predictor contract.")
    reference = load_serving_reference(path, pin, bundle_pin, predictors)
    monitor = LiveDriftMonitor(reference["reference"], predictors)
    engine = engine_factory(bundle_directory, bundle_pin)
    try:
        observed = ObservedEngine(engine, monitor)
    except BaseException:
        engine.close()
        raise
    LOGGER.info("Verified serving drift reference: sha256=%s", pin)
    return observed


def drift_samples(monitor):
    """Produce bounded series from one coherent in-memory window snapshot."""
    state = monitor.snapshot()
    lines = []
    gauges = {
        "drift_snapshot_ok": 1,
        "drift_window_generation": state["generation"],
        "drift_window_age_seconds": state["window_age_seconds"],
        "drift_window_seconds": state["window_seconds"],
        "drift_maximum_users": state["maximum_users"],
        "drift_minimum_users_per_cohort": monitor.minimum_users,
        "drift_warning_threshold": WARNING,
        "drift_alert_threshold": ALERT,
    }
    for name, value in gauges.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid drift gauge.")
        lines.extend([metric_type(name, "gauge"), sample(name, value)])
    name = "drift_observations_total"
    lines.append(metric_type(name, "counter"))
    for outcome in OUTCOMES:
        lines.append(sample(name, state["outcomes"][outcome], (("outcome", outcome),)))
    for name in (
        "drift_cohort_users",
        "drift_candidate_rows",
        "drift_cohort_ready",
        "drift_status_count",
        "drift_psi",
    ):
        lines.append(metric_type(name, "gauge"))
    for cohort in COHORTS:
        entry = state["cohorts"][cohort]
        label = (("cohort", cohort),)
        lines.extend(
            [
                sample("drift_cohort_users", entry["users"], label),
                sample("drift_candidate_rows", entry["candidate_rows"], label),
                sample("drift_cohort_ready", int(entry["ready"]), label),
            ]
        )
        if not entry["ready"]:
            # Omission, not zero: insufficient samples are not stable inputs.
            continue
        if set(entry["metrics"]) != {*monitor.predictors, SCORE}:
            raise ValueError("Unexpected drift metric inventory.")
        for status in STATUSES:
            lines.append(
                sample(
                    "drift_status_count",
                    entry["status_counts"][status],
                    (*label, ("status", status)),
                )
            )
        for feature in (*monitor.predictors, SCORE):
            value = entry["metrics"][feature]["psi"]
            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid drift PSI.")
            lines.append(
                sample("drift_psi", value, (*label, ("distribution", feature)))
            )
    # Never include a user ID, token, reference hash, raw bin, or query value.
    return "\n".join(lines) + "\n"


class DriftMetrics(Metrics):
    def __init__(self, monitor):
        super().__init__()
        self.monitor = monitor

    def render(self, admission):
        original = super().render(admission)
        try:
            return original + drift_samples(self.monitor)
        except Exception:  # noqa: BLE001 - preserve operational scrape on telemetry failure
            # Omit all drift values when the snapshot cannot be trusted.
            return (
                original
                + metric_type("drift_snapshot_ok", "gauge")
                + "\n"
                + sample("drift_snapshot_ok", 0)
                + "\n"
            )


def create_drift_app(
    settings=None,
    engine_factory=default_engine_factory,
    *,
    reference_path=None,
    reference_pin=None,
    predictors=None,
):
    def factory(directory, bundle_pin):
        return make_observed_engine(
            directory,
            bundle_pin,
            engine_factory,
            reference_path,
            reference_pin,
            predictors,
        )

    application = create_monitored_app(settings, factory)
    monitored_lifespan = application.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app):
        async with monitored_lifespan(app):
            runtime = app.state.runtime
            telemetry = DriftMetrics(runtime.runtime.engine.monitor)
            # Existing middleware, scrape route and queue share one metrics object.
            runtime.metrics = telemetry
            app.state.telemetry = telemetry
            yield

    application.router.lifespan_context = lifespan
    return application


app = create_drift_app()
