"""Test fixed-size metrics and instrumented HTTP without the real model bundle."""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

from fastapi.testclient import TestClient

from api.monitored import Histogram, Metrics, create_monitored_app
from api.settings import APISettings
from scripts.smoke_monitoring import (
    histogram_valid,
    interval_histogram,
    metric,
    parse_metrics,
    reconcile,
)

PIN = "a" * 64
SECRET = "private-local-test-key"


class Engine:
    def __init__(self):
        self.provenance = {
            "portable": True,
            "bundle_version": "1.0.0",
            "bundle_manifest_sha256": PIN,
            "train_max_timestamp": 1538551305,
            "training_rows": 25600164,
            "training_catalog_movies": 50977,
        }
        self.entered = threading.Event()
        self.resume = threading.Event()
        self.closed = False

    def recommend(self, user_id, top_k):
        if user_id == 1:
            self.entered.set()
            if not self.resume.wait(3):
                raise RuntimeError("Test worker timed out.")
        if user_id == 99:
            raise RuntimeError("Synthetic engine error.")
        return SimpleNamespace(
            user_id=user_id,
            requested_top_k=top_k,
            candidate_count=0,
            user_is_cold=True,
            retrieval_personalized=False,
            retrieval_policy="rrf_dot_popularity_cosine",
            ranking_policy="retrieval_ranker_all_users_a25",
            query_timestamp=1538551306,
            recommendations=(),
            elapsed_ms=0.1,
        )

    def close(self):
        self.closed = True


def labels(status):
    return (("route", "recommendations"), ("status", status))


class HistogramTests(unittest.TestCase):
    def test_boundary_and_overflow_buckets(self):
        h = Histogram()
        for value in (0.005, 0.006, 10):
            h.observe(value)
        result = parse_metrics("\n".join(h.samples("test")) + "\n")
        self.assertEqual(metric(result, "test_bucket", (("le", "0.005"),)), 1)
        self.assertEqual(metric(result, "test_bucket", (("le", "0.01"),)), 2)
        self.assertEqual(metric(result, "test_bucket", (("le", "+Inf"),)), 3)
        self.assertTrue(histogram_valid(result, "test"))

    def test_interval_uses_only_new_observations(self):
        histogram = Histogram()
        histogram.observe(2.0)
        before = parse_metrics("\n".join(histogram.samples("test")) + "\n")
        histogram.observe(0.03)
        histogram.observe(0.07)
        after = parse_metrics("\n".join(histogram.samples("test")) + "\n")
        summary = interval_histogram(before, after, "test")
        self.assertEqual(summary["observations"], 2)
        self.assertAlmostEqual(summary["mean_ms"], 50)
        self.assertEqual(summary["p95_bucket_upper_bound_ms"], 75)

    def test_interval_overflow_and_empty(self):
        histogram = Histogram()
        before = parse_metrics("\n".join(histogram.samples("test")) + "\n")
        self.assertIsNone(interval_histogram(before, before, "test")["mean_ms"])
        histogram.observe(6.0)
        after = parse_metrics("\n".join(histogram.samples("test")) + "\n")
        summary = interval_histogram(before, after, "test")
        self.assertIsNone(summary["p95_bucket_upper_bound_ms"])
        self.assertTrue(summary["p95_exceeds_largest_finite_bucket"])

    def test_route_and_status_cardinality_is_bounded(self):
        metrics = Metrics()
        initial = len(metrics.http_histograms)
        for counter in range(1000):
            metrics.observe_http(f"/private/{counter}", 600 + counter, 0.1)
        self.assertEqual(len(metrics.http_histograms), initial + 1)
        self.assertEqual(metrics.http_counts[("other", "other")], 1000)

    def test_parser_rejects_nonfinite_duplicate_and_truncated(self):
        for document in (
            "recommendiq_a NaN\n",
            "recommendiq_a 1\nrecommendiq_a 2\n",
            "recommendiq_a 1",
            "foreign_a 1\n",
            "recommendiq_a -1\n",
        ):
            with self.subTest(document=document), self.assertRaises(ValueError):
                parse_metrics(document)


class HTTPMonitoringTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.app = create_monitored_app(
            APISettings(Path("/local/bundle"), PIN, SECRET), lambda *_args: self.engine
        )
        self.headers = {"X-API-Key": SECRET}

    def scrape(self, client):
        response = client.get("/metrics", headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertIn("version=0.0.4", response.headers["content-type"])
        self.assertNotIn(SECRET, response.text)
        self.assertNotIn(PIN, response.text)
        return parse_metrics(response.text)

    def recommend(self, client, user):
        return client.post(
            "/v1/recommendations", json={"user_id": user}, headers=self.headers
        )

    def test_metrics_authorized_and_scrape_not_self_counted(self):
        with TestClient(self.app) as client:
            self.assertEqual(client.get("/metrics").status_code, 401)
            first = self.scrape(client)
            second = self.scrape(client)
            self.assertEqual(
                {key: value for key, value in first.items() if key.endswith("_total")},
                {key: value for key, value in second.items() if key.endswith("_total")},
            )
            self.assertTrue(
                second["recommendiq_uptime_seconds"]
                >= first["recommendiq_uptime_seconds"]
            )

    def test_success_validation_and_worker_failure_are_separate(self):
        with TestClient(self.app) as client:
            self.assertEqual(self.recommend(client, 123456).status_code, 200)
            self.assertEqual(self.recommend(client, 0).status_code, 422)
            self.assertEqual(self.recommend(client, 99).status_code, 500)
            self.assertEqual(client.get("/private-user-123456").status_code, 404)
            response = client.get("/metrics", headers=self.headers)
            self.assertNotIn("private-user-123456", response.text)
            samples = parse_metrics(response.text)
            for status in ("200", "422", "500"):
                self.assertEqual(
                    metric(samples, "http_requests_total", labels(status)), 1
                )
            self.assertEqual(metric(samples, "inference_completed_total"), 2)
            self.assertEqual(
                metric(
                    samples, "worker_duration_seconds_count", (("outcome", "error"),)
                ),
                1,
            )
            self.assertEqual(
                metric(samples, "worker_duration_seconds_count", (("outcome", "ok"),)),
                1,
            )
            self.assertEqual(metric(samples, "queue_wait_seconds_count"), 2)
            self.assertEqual(metric(samples, "queue_pending"), 0)
        self.assertTrue(self.engine.closed)

    def test_overflow_and_live_gauges_reconcile(self):
        with TestClient(self.app) as client, ThreadPoolExecutor(max_workers=8) as pool:
            before = self.scrape(client)
            active = pool.submit(self.recommend, client, 1)
            try:
                self.assertTrue(self.engine.entered.wait(1))
                waiting = [
                    pool.submit(self.recommend, client, 10 + i) for i in range(7)
                ]
                deadline = monotonic() + 0.8
                while monotonic() < deadline:
                    current = self.scrape(client)
                    if metric(current, "queue_pending") == 7:
                        break
                    sleep(0.005)
                self.assertEqual(metric(current, "queue_pending"), 7)
                self.assertEqual(metric(current, "inference_active"), 1)
                busy = self.recommend(client, 55)
                self.assertEqual(busy.status_code, 503)
                self.assertEqual(busy.headers["Retry-After"], "1")
                self.assertEqual(client.get("/health/ready").status_code, 200)
            finally:
                self.engine.resume.set()
            self.assertEqual(active.result().status_code, 200)
            self.assertTrue(
                all(future.result().status_code == 200 for future in waiting)
            )
            self.assertEqual(self.recommend(client, 0).status_code, 422)
            after = self.scrape(client)
            counts, checks = reconcile(before, after, 8, 1, 1, 1)
            self.assertTrue(all(checks.values()), checks)
            self.assertEqual(counts["queue_full"], 1)
            self.assertEqual(counts["queue_timeout"], 0)

    def test_restart_resets_metrics(self):
        with TestClient(self.app) as client:
            self.assertEqual(self.recommend(client, 2).status_code, 200)
            self.assertEqual(metric(self.scrape(client), "inference_started_total"), 1)
        with TestClient(self.app) as client:
            self.assertEqual(metric(self.scrape(client), "inference_started_total"), 0)
            self.assertEqual(metric(self.scrape(client), "queue_pending"), 0)


if __name__ == "__main__":
    unittest.main()
