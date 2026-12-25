"""Isolated HTTP and telemetry tests with a synthetic frozen-ranker contract."""

import json
import unittest
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from api.drift_monitored import DriftMetrics, create_drift_app, drift_samples
from api.queued import QueuedRuntime
from api.settings import APISettings
from scripts.smoke_live_drift import (
    AGE,
    PREFIX,
    check_initial,
    compare_drift,
    matching,
    vector_samples,
)
from scripts.smoke_monitoring import metric, parse_metrics
from src.monitoring.drift import (
    ALERT,
    COHORTS,
    MIN_USERS,
    SCORE,
    WARNING,
    digest,
    fit_reference,
)
from src.monitoring.live_drift import LiveDriftMonitor

PIN = "b" * 64
SECRET = "local-fixture-api-key"
PREDICTORS = ("user_is_cold", *(f"feature_{i}" for i in range(63)))
BUDGET = 200


def matrix(cold):
    return np.column_stack(
        (
            np.full(BUDGET, cold, dtype=np.float32),
            np.tile(np.arange(BUDGET, dtype=np.float32)[:, None], (1, 63)),
        )
    ).astype(np.float32)


class Ranker:
    def predict(self, values):
        return values[:, 1] / np.float32(BUDGET)


def reference_document():
    users = np.repeat(np.arange(60) + 1, BUDGET)
    cold = (users % 2 == 0).astype(np.float32)
    value = np.tile(np.arange(BUDGET, dtype=np.float32), 60)
    columns = dict.fromkeys(PREDICTORS, value)
    columns["user_is_cold"] = cold
    columns[SCORE] = (value / np.float32(BUDGET)).astype(np.float64)
    histograms = fit_reference(columns, users, cold, np.ones(len(users), dtype=bool))
    return {
        "status": "passed",
        "task": "float32_serving_drift_reference",
        "bundle_manifest_sha256": PIN,
        "predictors": list(PREDICTORS),
        "monitored_score": SCORE,
        "predictor_dtype": "float32",
        "candidate_budget": 200,
        "minimum_users_per_cohort": MIN_USERS,
        "thresholds_heuristic": {"warning": WARNING, "alert": ALERT},
        "reference": histograms,
    }


@dataclass(frozen=True)
class Item:
    movie_id: int
    title: str
    genres: str
    rank: int
    retrieval_rank: int
    score: float


@dataclass(frozen=True)
class Result:
    user_id: int
    requested_top_k: int
    candidate_count: int
    user_is_cold: bool
    retrieval_personalized: bool
    retrieval_policy: str
    ranking_policy: str
    query_timestamp: int
    recommendations: tuple
    elapsed_ms: float


class Engine:
    def __init__(self):
        self._ranker = Ranker()
        self._lock = RLock()
        self.provenance = {
            "portable": True,
            "bundle_version": "1.0.0",
            "bundle_manifest_sha256": PIN,
            "train_max_timestamp": 1538551305,
            "training_rows": 25600164,
            "training_catalog_movies": 50977,
        }
        self.closed = False
        self.fail = False
        self.partial = False

    def recommend(self, user_id, top_k):
        with self._lock:
            cold = user_id % 2 == 0
            values = matrix(cold)
            if self.partial:
                values = values[:4]
            scores = self._ranker.predict(values)
            if self.fail:
                raise RuntimeError("Fixture inference failure.")
            items = tuple(
                Item(i + 1, "Movie", "Drama", i + 1, i + 1, float(scores[i]))
                for i in range(min(top_k, len(scores)))
            )
            return Result(
                user_id,
                top_k,
                len(scores),
                cold,
                not cold,
                "rrf_dot_popularity_cosine",
                "retrieval_ranker_all_users_a25",
                1538551306,
                items,
                0.0,
            )

    def close(self):
        self.closed = True


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def observe(monitor, user):
    cold = user % 2 == 0
    values = matrix(cold)
    batch = monitor.compute_bins(values, Ranker().predict(values))
    return monitor.commit(
        monitor.plan(user),
        SimpleNamespace(candidate_count=BUDGET, user_is_cold=cold),
        batch,
    )


class ReferenceFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = reference_document()

    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "reference.json"
        self.path.write_text(json.dumps(self.document), encoding="utf-8")
        self.pin = digest(self.path)
        self.engine = Engine()
        self.settings = APISettings(Path("/local/bundle"), PIN, SECRET)
        self.headers = {"X-API-Key": SECRET}

    def app(self, **overrides):
        args = {
            "reference_path": self.path,
            "reference_pin": self.pin,
            "predictors": PREDICTORS,
        }
        return create_drift_app(
            self.settings, lambda *_: self.engine, **(args | overrides)
        )

    def direct(self, client):
        response = client.get("/metrics", headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(SECRET, response.text)
        self.assertNotIn(self.pin, response.text)
        return parse_metrics(response.text)

    def recommend(self, client, user_id, top_k=10):
        return client.post(
            "/v1/recommendations",
            headers=self.headers,
            json={"user_id": user_id, "top_k": top_k},
        )

    def test_startup_rejects_wrong_reference_pin_before_engine_open(self):
        factory_calls = []
        app = create_drift_app(
            self.settings,
            lambda *_: factory_calls.append(1),
            reference_path=self.path,
            reference_pin="1" * 64,
            predictors=PREDICTORS,
        )
        with self.assertRaises(ValueError), TestClient(app):
            self.fail("Startup must reject wrong pin.")
        self.assertEqual(factory_calls, [])

    def test_startup_rejects_missing_reference_pin(self):
        with self.assertRaises(ValueError), TestClient(self.app(reference_pin="")):
            self.fail("Startup must require reference pin.")

    def test_startup_rejects_mismatched_bundle(self):
        other = dict(self.document, bundle_manifest_sha256="c" * 64)
        self.path.write_text(json.dumps(other), encoding="utf-8")
        with (
            self.assertRaises(ValueError),
            TestClient(self.app(reference_pin=digest(self.path))),
        ):
            self.fail("Startup must reject different bundle.")

    def test_empty_window_and_authorization(self):
        with TestClient(self.app()) as client:
            self.assertEqual(client.get("/metrics").status_code, 401)
            samples = self.direct(client)
            self.assertTrue(check_initial(samples))
            self.assertEqual(metric(samples, "drift_minimum_users_per_cohort"), 30)
            self.assertEqual(metric(samples, "queue_capacity"), 7)
        self.assertTrue(self.engine.closed)

    def test_top_k_full_budget_duplicate_and_operational_metrics(self):
        with TestClient(self.app()) as client:
            first = self.recommend(client, 777777, 10).json()
            second = self.recommend(client, 777777, 5).json()
            self.assertEqual(first["recommendations"][:5], second["recommendations"])
            self.assertEqual(first["candidate_count"], 200)
            samples = self.direct(client)
            self.assertEqual(
                metric(samples, "drift_observations_total", (("outcome", "observed"),)),
                1,
            )
            self.assertEqual(
                metric(
                    samples, "drift_observations_total", (("outcome", "duplicate"),)
                ),
                1,
            )
            self.assertEqual(
                metric(samples, "drift_candidate_rows", (("cohort", "warm"),)), 200
            )
            self.assertEqual(metric(samples, "inference_completed_total"), 2)
            self.assertNotIn(
                "777777", client.get("/metrics", headers=self.headers).text
            )

    def test_invalid_and_failed_queries_do_not_add_observations(self):
        with TestClient(self.app()) as client:
            self.assertEqual(self.recommend(client, 0).status_code, 422)
            self.engine.fail = True
            self.assertEqual(self.recommend(client, 1).status_code, 500)
            samples = self.direct(client)
            self.assertEqual(
                metric(samples, "drift_cohort_users", (("cohort", "all"),)), 0
            )

    def test_partial_candidate_pool_excluded(self):
        self.engine.partial = True
        with TestClient(self.app()) as client:
            self.assertEqual(self.recommend(client, 1).status_code, 200)
            samples = self.direct(client)
            self.assertEqual(
                metric(samples, "drift_observations_total", (("outcome", "partial"),)),
                1,
            )
            self.assertEqual(
                metric(samples, "drift_cohort_users", (("cohort", "all"),)), 0
            )

    def test_readiness_cohorts_and_fixed_cardinality(self):
        app = self.app()
        with TestClient(app) as client:
            for user in range(1, 60, 2):
                self.assertEqual(self.recommend(client, user).status_code, 200)
            warm = self.direct(client)
            self.assertEqual(
                metric(warm, "drift_cohort_ready", (("cohort", "warm"),)), 1
            )
            self.assertEqual(
                metric(warm, "drift_cohort_ready", (("cohort", "cold"),)), 0
            )
            self.assertFalse(
                any(key.startswith(PREFIX + 'psi{cohort="cold"') for key in warm)
            )
            for user in range(2, 61, 2):
                self.assertEqual(self.recommend(client, user).status_code, 200)
            full = self.direct(client)
            self.assertEqual(sum(key.startswith(PREFIX) for key in full), 227)
            for cohort in COHORTS:
                self.assertEqual(
                    metric(
                        full,
                        "drift_status_count",
                        (("cohort", cohort), ("status", "stable")),
                    ),
                    65,
                )
            self.assertEqual(
                metric(full, "drift_candidate_rows", (("cohort", "all"),)), 12000
            )
            self.assertEqual(metric(full, "inference_completed_total"), 60)
            expected = {
                cohort: {
                    "users": 60 if cohort == "all" else 30,
                    "rows": 12000 if cohort == "all" else 6000,
                    "metrics": {name: {"psi": 0.0} for name in (*PREDICTORS, SCORE)},
                }
                for cohort in COHORTS
            }
            differences, counts, inventory = compare_drift(full, expected, PREDICTORS)
            self.assertEqual(differences, dict.fromkeys(COHORTS, 0.0))
            self.assertTrue(all(row["stable"] == 65 for row in counts.values()))
            self.assertEqual(inventory["all"], 12000)

    def test_metrics_failure_preserves_operational_metrics(self):
        app = self.app()
        with TestClient(app) as client:
            monitor = app.state.runtime.runtime.engine.monitor
            with patch.object(
                monitor, "snapshot", side_effect=RuntimeError("private fixture message")
            ):
                samples = self.direct(client)
                self.assertEqual(metric(samples, "drift_snapshot_ok"), 0)
                self.assertEqual(metric(samples, "queue_capacity"), 7)
                self.assertEqual(sum(key.startswith(PREFIX) for key in samples), 1)
                self.assertEqual(self.recommend(client, 1).status_code, 200)

    def test_rotation_removes_stale_psi_without_resetting_lifetime_counts(self):
        clock = Clock()
        monitor = LiveDriftMonitor(self.document["reference"], PREDICTORS, clock=clock)
        for user in range(1, 60, 2):
            observe(monitor, user)
        before = parse_metrics(drift_samples(monitor))
        self.assertEqual(metric(before, "drift_cohort_ready", (("cohort", "warm"),)), 1)
        clock.now = 900
        after = parse_metrics(drift_samples(monitor))
        self.assertEqual(metric(after, "drift_window_generation"), 2)
        self.assertEqual(
            metric(after, "drift_observations_total", (("outcome", "observed"),)), 30
        )
        self.assertFalse(any(key.startswith(PREFIX + "psi{") for key in after))

    def test_runtime_metrics_render_with_existing_queue(self):
        monitor = LiveDriftMonitor(self.document["reference"], PREDICTORS)
        runtime = QueuedRuntime(SimpleNamespace(settings=None, info=None))
        samples = parse_metrics(DriftMetrics(monitor).render(runtime.snapshot()))
        self.assertEqual(metric(samples, "queue_capacity"), 7)
        self.assertTrue(check_initial(samples))


class VectorTests(unittest.TestCase):
    def test_vector_normalizes_prometheus_labels(self):
        response = {
            "status": "success",
            "data": {
                "resultType": "vector",
                "result": [
                    {
                        "metric": {
                            "__name__": PREFIX + "psi",
                            "instance": "api:8000",
                            "job": "recommendiq",
                            "distribution": "ranker_score",
                            "cohort": "warm",
                        },
                        "value": [1, "0.25"],
                    },
                ],
            },
        }
        self.assertEqual(
            vector_samples(response),
            {PREFIX + 'psi{cohort="warm",distribution="ranker_score"}': 0.25},
        )

    def test_vector_rejects_nonfinite_or_foreign_target(self):
        for instance, value in (("api:8000", "NaN"), ("other:8000", "1")):
            with self.subTest(instance=instance), self.assertRaises(ValueError):
                vector_samples(
                    {
                        "status": "success",
                        "data": {
                            "resultType": "vector",
                            "result": [
                                {
                                    "metric": {
                                        "__name__": PREFIX + "snapshot_ok",
                                        "instance": instance,
                                        "job": "recommendiq",
                                    },
                                    "value": [1, value],
                                },
                            ],
                        },
                    }
                )

    def test_matching_ignores_age_but_not_stale_or_missing_labels(self):
        expected = {
            AGE: 5.0,
            PREFIX + "window_seconds": 900.0,
            PREFIX + "snapshot_ok": 1.0,
        }
        self.assertTrue(matching(expected | {AGE: 10.0}, expected))
        self.assertFalse(matching(expected | {AGE: 900.0}, expected))
        self.assertFalse(matching(expected | {PREFIX + "extra": 1.0}, expected))
        self.assertFalse(matching({AGE: 1.0}, expected))


if __name__ == "__main__":
    unittest.main()
