"""Bounded, process-local monitoring of successful frozen ranker computations."""

import hashlib
import secrets
from collections import Counter
from dataclasses import dataclass, replace
from threading import RLock
from time import monotonic, perf_counter

import numpy as np

from src.monitoring.drift import (
    ALERT,
    COHORTS,
    MIN_USERS,
    SCORE,
    WARNING,
    digest,
    drift_status,
    finite_vector,
    histogram_counts,
    psi,
    read_json,
    require_fields,
)

WINDOW_SECONDS = 900
MAX_USERS = 2048
OUTCOMES = (
    "observed",
    "duplicate",
    "capacity",
    "partial",
    "boundary",
    "capture_error",
)


def load_serving_reference(path, reference_pin, bundle_pin, predictors):
    if not reference_pin or digest(path) != reference_pin:
        raise ValueError("Serving drift reference hash differs from trusted pin.")
    document = read_json(path)
    require_fields(
        document,
        {
            "status": "passed",
            "task": "float32_serving_drift_reference",
            "bundle_manifest_sha256": bundle_pin,
            "predictors": list(predictors),
            "monitored_score": SCORE,
            "predictor_dtype": "float32",
            "candidate_budget": 200,
            "minimum_users_per_cohort": MIN_USERS,
            "thresholds_heuristic": {"warning": WARNING, "alert": ALERT},
        },
        "Serving drift reference",
    )
    validate_reference(document["reference"], tuple(predictors), 200, MIN_USERS)
    return document


def validate_reference(reference, predictors, budget, minimum):
    if (
        len(set(predictors)) != len(predictors)
        or SCORE in predictors
        or "user_is_cold" not in predictors
        or set(reference) != set(COHORTS)
        or budget < 1
        or minimum < 1
    ):
        raise ValueError("Invalid drift reference contract.")
    for cohort in COHORTS:
        item = reference[cohort]
        if (
            item["users"] < minimum
            or item["rows"] != item["users"] * budget
            or set(item["histograms"]) != {*predictors, SCORE}
        ):
            raise ValueError("Invalid reference histogram inventory.")
        for definition in item["histograms"].values():
            kind = definition["kind"]
            edges = np.asarray(definition["edges"], dtype=np.float64)
            counts = np.asarray(definition["counts"])
            bounds = finite_vector([definition["minimum"], definition["maximum"]])
            if (
                bounds[0] > bounds[1]
                or edges.ndim != 1
                or not np.isfinite(edges).all()
                or np.any(np.diff(edges) <= 0)
                or np.any((edges < bounds[0]) | (edges > bounds[1]))
                or kind not in ("categorical", "quantile")
                or (kind == "categorical" and not 1 <= len(edges) <= 20)
                or (kind == "quantile" and len(edges) > 9)
                or counts.shape != (len(edges) + (1 if kind == "categorical" else 3),)
                or not np.issubdtype(counts.dtype, np.integer)
                or np.any(counts < 0)
                or counts.sum() != item["rows"]
            ):
                raise ValueError("Invalid reference histogram definition.")
            if kind == "categorical" and counts[-1] != 0:
                raise ValueError("Reference contains an unknown category.")
            if kind == "quantile" and (counts[0] or counts[-1]):
                raise ValueError("Reference contains out-of-range values.")
    if (
        reference["all"]["users"]
        != reference["warm"]["users"] + reference["cold"]["users"]
    ):
        raise ValueError("Reference cohort counts do not reconcile.")


@dataclass(frozen=True)
class Plan:
    generation: int
    token: bytes
    reason: str


@dataclass(frozen=True)
class CandidateBins:
    cohort: str
    counts: dict


class LiveDriftMonitor:
    """One tumbling time window; each full-budget user counts once per window.

    No raw identifiers, matrices, predictions or histories are retained.
    Keyed ephemeral user tokens support deduplication only, rotate on each
    boundary, never appear in a snapshot and are bounded by maximum_users.
    """

    def __init__(
        self,
        reference,
        predictors,
        *,
        budget=200,
        minimum_users=MIN_USERS,
        maximum_users=MAX_USERS,
        window_seconds=WINDOW_SECONDS,
        clock=monotonic,
    ):
        self.predictors = tuple(predictors)
        validate_reference(reference, self.predictors, budget, minimum_users)
        if maximum_users < 2 * minimum_users or window_seconds <= 0:
            raise ValueError("Invalid monitoring window capacity.")
        self.reference = reference
        self.budget = budget
        self.minimum_users = minimum_users
        self.maximum_users = maximum_users
        self.window_seconds = window_seconds
        self.clock = clock
        self.lock = RLock()
        self.outcomes = Counter(dict.fromkeys(OUTCOMES, 0))
        self.generation = 0
        self._reset(self.clock())

    def _reset(self, now):
        self.generation += 1
        self.started = now
        self.key = secrets.token_bytes(32)
        self.seen = set()
        self.users = dict.fromkeys(COHORTS, 0)
        self.counts = {
            cohort: {
                name: np.zeros(len(definition["counts"]), dtype=np.int64)
                for name, definition in self.reference[cohort]["histograms"].items()
            }
            for cohort in COHORTS
        }

    def _rotate(self):
        now = self.clock()
        if now - self.started >= self.window_seconds:
            self._reset(now)
        return now

    def plan(self, user_id):
        with self.lock:
            self._rotate()
            token = hashlib.blake2b(
                str(user_id).encode(), key=self.key, digest_size=16
            ).digest()
            reason = (
                "duplicate"
                if token in self.seen
                else "capacity"
                if len(self.seen) >= self.maximum_users
                else "eligible"
            )
            return Plan(self.generation, token, reason)

    def compute_bins(self, matrix, raw_scores):
        matrix = np.asarray(matrix)
        raw = finite_vector(raw_scores)
        if (
            matrix.dtype != np.float32
            or matrix.shape != (self.budget, len(self.predictors))
            or not np.isfinite(matrix).all()
            or raw.shape != (self.budget,)
        ):
            raise ValueError("Candidate predictor/score contract differs.")
        cold = matrix[:, self.predictors.index("user_is_cold")]
        if not np.isin(cold, (0, 1)).all() or not np.all(cold == cold[0]):
            raise ValueError("Invalid per-query cohort.")
        cohort = "cold" if cold[0] else "warm"
        values = {name: matrix[:, index] for index, name in enumerate(self.predictors)}
        values[SCORE] = raw
        counts = {
            name: {
                feature: histogram_counts(
                    vector, self.reference[name]["histograms"][feature]
                )
                for feature, vector in values.items()
            }
            for name in ("all", cohort)
        }
        return CandidateBins(cohort, counts)

    def record_error(self):
        with self.lock:
            self.outcomes["capture_error"] += 1

    def commit(self, plan, result, batch):
        """Only commit after the entire engine request has succeeded."""
        with self.lock:
            self._rotate()
            if plan is None:
                reason = "capture_error"
            elif plan.generation != self.generation:
                reason = "boundary"
            elif result.candidate_count != self.budget:
                reason = "partial"
            elif plan.token in self.seen:
                reason = "duplicate"
            elif len(self.seen) >= self.maximum_users:
                reason = "capacity"
            elif (
                batch is None
                or batch.cohort != ("cold" if result.user_is_cold else "warm")
                or set(batch.counts) != {"all", batch.cohort}
            ):
                reason = "capture_error"
            else:
                # Validate the whole transaction before updating any counter.
                reason = "observed"
                for cohort, distributions in batch.counts.items():
                    if set(distributions) != set(self.counts[cohort]):
                        reason = "capture_error"
                        break
                    for name, counts in distributions.items():
                        if (
                            counts.shape != self.counts[cohort][name].shape
                            or not np.issubdtype(counts.dtype, np.integer)
                            or np.any(counts < 0)
                            or counts.sum() != self.budget
                        ):
                            reason = "capture_error"
                            break
                    if reason != "observed":
                        break
                if reason == "observed":
                    for cohort, distributions in batch.counts.items():
                        for name, counts in distributions.items():
                            self.counts[cohort][name] += counts
                        self.users[cohort] += 1
                    self.seen.add(plan.token)
            self.outcomes[reason] += 1
            return reason

    def snapshot(self, *, include_counts=False):
        """Copy aggregates under lock; compute PSI after releasing the lock."""
        with self.lock:
            now = self._rotate()
            generation = self.generation
            age = now - self.started
            users = dict(self.users)
            outcomes = dict(self.outcomes)
            counts = {
                cohort: {name: vector.copy() for name, vector in distributions.items()}
                for cohort, distributions in self.counts.items()
            }
        cohorts = {}
        for cohort, count in users.items():
            metrics = {}
            ready = count >= self.minimum_users
            if ready:
                for name, vector in counts[cohort].items():
                    value = psi(
                        self.reference[cohort]["histograms"][name]["counts"],
                        vector,
                    )
                    metrics[name] = {"psi": value, "status": drift_status(value)}
            item = {
                "users": count,
                "candidate_rows": count * self.budget,
                "ready": ready,
                "metrics": metrics,
                "status_counts": {
                    status: sum(row["status"] == status for row in metrics.values())
                    for status in ("stable", "warning", "alert")
                }
                if ready
                else None,
            }
            if include_counts:
                item["counts"] = {
                    name: vector.tolist() for name, vector in counts[cohort].items()
                }
            cohorts[cohort] = item
        return {
            "generation": generation,
            "window_age_seconds": age,
            "window_seconds": self.window_seconds,
            "maximum_users": self.maximum_users,
            "outcomes": outcomes,
            "cohorts": cohorts,
        }


class RankerTap:
    """Capture aggregate bins from the exact model input, not reconstructed SQL."""

    def __init__(self, ranker, monitor):
        self.ranker = ranker
        self.monitor = monitor
        self.active = False
        self.batch = None
        self.calls = 0

    def begin(self, active):
        self.active = active
        self.batch = None
        self.calls = 0

    def predict(self, matrix, *args, **kwargs):
        scores = self.ranker.predict(matrix, *args, **kwargs)
        if self.active:
            self.calls += 1
            if self.calls == 1:
                try:
                    self.batch = self.monitor.compute_bins(matrix, scores)
                except Exception:  # noqa: BLE001 - fail open at telemetry boundary
                    self.batch = None
            else:
                self.batch = None
        return scores

    def end(self):
        batch = self.batch
        self.active = False
        self.calls = 0
        self.batch = None
        return batch


class ObservedEngine:
    """Adapter for the existing single-worker PortableRecommendationEngine.

    Its ranker adapter forwards the exact predict output. The original model,
    private connection, ranking policy, and public response remain unchanged.
    Use only with the existing serialized engine/RLock contract.
    """

    def __init__(self, engine, monitor):
        self.engine = engine
        self.monitor = monitor
        self.ranker = engine._ranker
        self.tap = RankerTap(self.ranker, monitor)
        engine._ranker = self.tap

    @property
    def provenance(self):
        return self.engine.provenance

    def recommend(self, user_id, top_k=10):
        started = perf_counter()
        with self.engine._lock:
            try:
                plan = self.monitor.plan(user_id)
            except Exception:  # noqa: BLE001 - inference remains available
                plan = None
            self.tap.begin(plan is not None and plan.reason == "eligible")
            try:
                result = self.engine.recommend(user_id, top_k)
            finally:
                batch = self.tap.end()
            try:
                self.monitor.commit(plan, result, batch)
            except Exception:  # noqa: BLE001 - inference remains available
                self.monitor.record_error()
            return replace(
                result, elapsed_ms=round((perf_counter() - started) * 1000, 4)
            )

    def close(self):
        with self.engine._lock:
            self.engine._ranker = self.ranker
            self.engine.close()
