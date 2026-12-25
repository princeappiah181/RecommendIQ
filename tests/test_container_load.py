"""Test deterministic load scheduling and response classification without Docker."""

import unittest
from types import SimpleNamespace

import httpx
import numpy as np

from api.schemas import RANKING_POLICY, RETRIEVAL_POLICY
from scripts.load_container import (
    BUSY_DETAIL,
    Outcome,
    describe,
    recommendation_request,
    run_trial,
    workload,
)


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(bundle_version="1.0.0")
        self.expected = {
            "userId": np.repeat(17, 200),
            "movieId": np.arange(1, 201),
            "recommendation_rank": np.arange(1, 201),
            "retrieval_rank": np.arange(1, 201),
            "user_is_cold": np.zeros(200, dtype=int),
            "timestamp": np.repeat(1538551306, 200),
            "final_score": np.linspace(1, 0, 200),
        }
        self.case = (17, self.expected)
        self.headers = {"X-Request-ID": "test-id", "Cache-Control": "no-store"}
        self.payload = {
            "request_id": "test-id",
            "user_id": 17,
            "requested_top_k": 200,
            "candidate_count": 200,
            "returned_count": 200,
            "user_is_cold": False,
            "retrieval_personalized": True,
            "retrieval_policy": RETRIEVAL_POLICY,
            "ranking_policy": RANKING_POLICY,
            "query_timestamp": 1538551306,
            "bundle_version": "1.0.0",
            "inference_ms": 56.0,
            "recommendations": [
                {
                    "movie_id": i + 1,
                    "title": f"Movie {i}",
                    "genres": "Drama",
                    "rank": i + 1,
                    "retrieval_rank": i + 1,
                    "score": float(self.expected["final_score"][i]),
                }
                for i in range(200)
            ],
        }

    def client(self, status=200, payload=None, headers=None):
        def handler(request):
            if request.url.path == "/health/ready":
                return httpx.Response(
                    200,
                    json={"status": "ready", "bundle_version": "1.0.0"},
                    headers=self.headers,
                )
            return httpx.Response(
                status,
                json=self.payload if payload is None else payload,
                headers=self.headers if headers is None else headers,
            )

        return httpx.Client(
            base_url="http://127.0.0.1:18000", transport=httpx.MockTransport(handler)
        )

    def test_deterministic_balanced_workload(self):
        cases = [(i, None) for i in range(16)]
        a = workload(cases, 64, 42)
        self.assertEqual(a, workload(cases, 64, 42))
        self.assertTrue(all(a.count(case) == 4 for case in cases))

    def test_success_verifies_exact_parity(self):
        with self.client() as client:
            outcome = recommendation_request(client, self.case, self.model)
        self.assertEqual(outcome.kind, "success")
        self.assertEqual(outcome.score_difference, 0.0)
        self.assertEqual(outcome.engine_ms, 56.0)

    def test_busy_requires_standardized_contract(self):
        payload = {"detail": BUSY_DETAIL, "request_id": "test-id"}
        with self.client(503, payload, self.headers | {"Retry-After": "1"}) as client:
            outcome = recommendation_request(client, self.case, self.model)
        self.assertEqual(outcome.kind, "busy")
        with self.client(503, payload) as client:
            outcome = recommendation_request(client, self.case, self.model)
        self.assertEqual(outcome.kind, "unexpected_503")

    def test_wrong_movie_is_parity_error(self):
        self.payload["recommendations"][0]["movie_id"] = 900
        with self.client() as client:
            outcome = recommendation_request(client, self.case, self.model)
        self.assertEqual(outcome.kind, "parity_error")

    def test_unexpected_status_not_busy(self):
        with self.client(500, {"detail": "failure"}) as client:
            outcome = recommendation_request(client, self.case, self.model)
        self.assertEqual(outcome.kind, "unexpected_status")

    def test_missing_request_id_detected(self):
        with self.client(headers={"Cache-Control": "no-store"}) as client:
            outcome = recommendation_request(client, self.case, self.model)
        self.assertEqual(outcome.kind, "contract_error")

    def test_success_and_busy_latencies_not_mixed(self):
        outcomes = [
            Outcome("success", 100.0, 90.0, 200, 0.0, False),
            Outcome("busy", 2.0, status=503),
            Outcome("unexpected_status", 20.0, status=500),
        ]
        result = describe(outcomes, [Outcome("healthy", 3.0)], 2.0)
        self.assertEqual(result["successes"], 1)
        self.assertEqual(result["busy_503"], 1)
        self.assertEqual(result["unexpected_failures"], 1)
        self.assertEqual(result["successful_http_latency_ms"]["median"], 100.0)
        self.assertEqual(result["busy_http_latency_ms"]["median"], 2.0)
        self.assertEqual(result["accepted_requests_per_second"], 0.5)
        self.assertEqual(result["health_failures"], 0)

    def test_no_success_does_not_invent_percentiles(self):
        result = describe([Outcome("busy", 2.0, status=503)], [], 1.0)
        self.assertIsNone(result["successful_http_latency_ms"])
        self.assertIsNone(result["maximum_final_score_absolute_difference"])

    def test_synchronized_waves_and_readiness(self):
        with self.client() as client:
            outcomes, health, duration = run_trial(
                client, self.model, [self.case] * 4, 2
            )
        self.assertEqual(len(outcomes), 4)
        self.assertEqual(len(health), 2)
        self.assertTrue(all(item.kind == "success" for item in outcomes))
        self.assertTrue(all(item.kind == "healthy" for item in health))
        self.assertGreater(duration, 0)


if __name__ == "__main__":
    unittest.main()
