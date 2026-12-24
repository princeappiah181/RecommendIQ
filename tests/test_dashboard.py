"""Dashboard API contract and presentation tests without a model or Streamlit."""

import json
import os
import unittest
from copy import deepcopy
from unittest.mock import patch

import httpx

from api.schemas import RANKING_POLICY, RETRIEVAL_POLICY
from dashboard.client import DashboardError, DashboardSettings, RecommendIQClient
from dashboard.presentation import cohort_label, recommendation_table, utc_label

PIN = "a" * 64
KEY = "local-dashboard-test-key"
TIMESTAMP = 1538551306


def model_metadata():
    return {
        "bundle_version": "1.0.0",
        "bundle_manifest_sha256": PIN,
        "training_rows": 25600164,
        "training_catalog_movies": 50977,
        "train_max_timestamp": TIMESTAMP - 1,
        "query_timestamp": TIMESTAMP,
        "predictor_count": 64,
        "candidate_budget": 200,
        "retrieval_policy": RETRIEVAL_POLICY,
        "ranking_policy": RANKING_POLICY,
        "retrieval_weight": 0.75,
        "ranker_weight": 0.25,
        "score_semantics": "within-query ranking score",
        "maximum_concurrent_inferences": 1,
    }


def recommendation(user=3799, top_k=2):
    return {
        "request_id": "request-17",
        "user_id": user,
        "requested_top_k": top_k,
        "candidate_count": 200,
        "returned_count": top_k,
        "user_is_cold": user == 200949,
        "retrieval_personalized": user != 200949,
        "retrieval_policy": RETRIEVAL_POLICY,
        "ranking_policy": RANKING_POLICY,
        "query_timestamp": TIMESTAMP,
        "bundle_version": "1.0.0",
        "recommendations": [
            {
                "movie_id": i + 101,
                "title": f"Movie {i + 1}",
                "genres": "Drama|Comedy",
                "rank": i + 1,
                "retrieval_rank": i + 3,
                "score": (200 - i) / 200,
            }
            for i in range(top_k)
        ],
        "inference_ms": 58.2,
    }


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.settings = DashboardSettings("http://127.0.0.1:8000", PIN, KEY)
        self.metadata = model_metadata()
        self.result = recommendation()
        self.calls = []
        self.response_status = 200
        self.response_headers = {
            "X-Request-ID": "request-17",
            "Cache-Control": "no-store",
        }

    def transport(self, request):
        self.calls.append(request)
        if request.url.path == "/health/ready":
            payload = {"status": "ready", "bundle_version": "1.0.0"}
        elif request.url.path == "/v1/model":
            payload = self.metadata
        else:
            payload = self.result
        return httpx.Response(
            self.response_status, json=payload, headers=self.response_headers
        )

    def client(self):
        return RecommendIQClient(
            self.settings, transport=httpx.MockTransport(self.transport)
        )

    def test_settings_require_pin_and_local_endpoint(self):
        for url in (
            "https://example.com",
            "http://localhost@evil.example",
            "http://user:pass@localhost",
            "http://localhost/path",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                DashboardSettings(url, PIN)
        with self.assertRaises(ValueError):
            DashboardSettings("http://localhost", "")
        with self.assertRaises(ValueError):
            DashboardSettings("http://localhost", PIN, "short")

    def test_environment_configuration_hides_key(self):
        with patch.dict(
            os.environ,
            {
                "RECOMMENDIQ_API_URL": "http://localhost:8000",
                "RECOMMENDIQ_BUNDLE_SHA256": PIN,
                "RECOMMENDIQ_API_KEY": KEY,
            },
        ):
            settings = DashboardSettings.from_env()
        self.assertEqual(settings.bundle_sha256, PIN)
        self.assertNotIn(KEY, repr(settings))

    def test_verified_request_and_key_header(self):
        with self.client() as client:
            model = client.verify_model()
            timed = client.recommend(3799, 2, model)
        self.assertEqual(timed.response.returned_count, 2)
        self.assertGreaterEqual(timed.http_ms, 0)
        self.assertEqual(timed.bundle_sha256, PIN)
        self.assertEqual(
            [req.url.path for req in self.calls],
            ["/health/ready", "/v1/model", "/v1/recommendations"],
        )
        self.assertTrue(all(req.headers["X-API-Key"] == KEY for req in self.calls))
        self.assertEqual(
            json.loads(self.calls[-1].content), {"user_id": 3799, "top_k": 2}
        )

    def test_metadata_pin_mismatch(self):
        self.metadata["bundle_manifest_sha256"] = "b" * 64
        with self.client() as client, self.assertRaisesRegex(DashboardError, "trusted"):
            client.verify_model()

    def test_wrong_weights_rejected(self):
        self.metadata["ranker_weight"] = 0.5
        with self.client() as client, self.assertRaises(DashboardError):
            client.verify_model()

    def test_busy_and_unauthorized_and_server_failure(self):
        for status, message in [
            (503, "busy"),
            (401, "authorization"),
            (500, "unsuccessful"),
        ]:
            self.response_status = status
            with (
                self.subTest(status=status),
                self.client() as client,
                self.assertRaisesRegex(DashboardError, message),
            ):
                client.verify_model()

    def test_invalid_request_rejected_before_post(self):
        with self.client() as client:
            model = client.verify_model()
            for user, top_k in [(True, 2), (0, 2), (3799, 0), (3799, 201)]:
                with (
                    self.subTest(user=user, top_k=top_k),
                    self.assertRaises(DashboardError),
                ):
                    client.recommend(user, top_k, model)
        self.assertEqual(len(self.calls), 2)

    def test_mismatched_user_rejected(self):
        self.result["user_id"] = 77
        with self.client() as client:
            model = client.verify_model()
            with self.assertRaisesRegex(DashboardError, "frozen response"):
                client.recommend(3799, 2, model)

    def test_duplicate_movies_rejected(self):
        self.result["recommendations"][1]["movie_id"] = 101
        with self.client() as client:
            model = client.verify_model()
            with self.assertRaises(DashboardError):
                client.recommend(3799, 2, model)

    def test_response_correlation_required(self):
        self.result["request_id"] = "wrong"
        with self.client() as client:
            model = client.verify_model()
            with self.assertRaisesRegex(DashboardError, "HTTP contract"):
                client.recommend(3799, 2, model)

    def test_sensitive_internal_field_rejected(self):
        self.result["recommendations"][0]["ranker_score"] = -3
        with self.client() as client:
            model = client.verify_model()
            with self.assertRaises(DashboardError):
                client.recommend(3799, 2, model)

    def test_cold_fallback(self):
        self.result = recommendation(200949)
        with self.client() as client:
            model = client.verify_model()
            result = client.recommend(200949, 2, model).response
        self.assertTrue(result.user_is_cold)
        self.assertFalse(result.retrieval_personalized)
        self.assertIn("popularity fallback", cohort_label(result))

    def test_empty_results(self):
        self.result.update(candidate_count=0, returned_count=0, recommendations=[])
        with self.client() as client:
            model = client.verify_model()
            result = client.recommend(3799, 2, model).response
        self.assertTrue(recommendation_table(result.recommendations).empty)

    def test_presentation_preserves_order_and_scores(self):
        original = deepcopy(self.result)
        with self.client() as client:
            model = client.verify_model()
            result = client.recommend(3799, 2, model).response
        frame = recommendation_table(result.recommendations)
        self.assertEqual(frame["Rank"].tolist(), [1, 2])
        self.assertEqual(frame["Rank movement"].tolist(), [2, 2])
        self.assertEqual(frame["Score"].tolist(), [1.0, 0.995])
        self.assertEqual(frame.loc[0, "Genres"], "Drama, Comedy")
        self.assertEqual(self.result, original)
        self.assertIn("UTC", utc_label(TIMESTAMP))

    def test_timeout_sanitized(self):
        def fail(request):
            raise httpx.ReadTimeout("private-internal-details", request=request)

        with (
            RecommendIQClient(
                self.settings, transport=httpx.MockTransport(fail)
            ) as client,
            self.assertRaisesRegex(DashboardError, "timed out"),
        ):
            client.verify_model()


if __name__ == "__main__":
    unittest.main()
