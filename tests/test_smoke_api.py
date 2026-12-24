"""Isolated tests of the HTTP smoke oracle and local-only address guard."""

import unittest

import numpy as np

from api.schemas import RANKING_POLICY, RETRIEVAL_POLICY
from scripts.smoke_api import loopback_url, verify_http_recommendations


class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.expected = {
            "userId": np.repeat(17, 200),
            "movieId": np.arange(100, 300),
            "recommendation_rank": np.arange(1, 201),
            "retrieval_rank": np.arange(200, 0, -1),
            "user_is_cold": np.zeros(200, dtype=int),
            "timestamp": np.repeat(1538551306, 200),
            "final_score": np.linspace(1, 0, 200),
        }
        self.payload = {
            "request_id": "request",
            "user_id": 17,
            "requested_top_k": 200,
            "candidate_count": 200,
            "returned_count": 200,
            "user_is_cold": False,
            "retrieval_personalized": True,
            "ranking_policy": RANKING_POLICY,
            "retrieval_policy": RETRIEVAL_POLICY,
            "query_timestamp": 1538551306,
            "bundle_version": "1.0.0",
            "inference_ms": 56.0,
            "recommendations": [
                {
                    "movie_id": 100 + i,
                    "title": f"Movie {i}",
                    "genres": "Drama",
                    "rank": 1 + i,
                    "retrieval_rank": 200 - i,
                    "score": float(self.expected["final_score"][i]),
                }
                for i in range(200)
            ],
        }

    def test_loopback_only(self):
        for address in (
            "http://localhost:8000",
            "http://127.0.0.1",
            "http://[::1]:9000",
        ):
            self.assertEqual(loopback_url(address), address)
        for address in (
            "https://example.com",
            "http://localhost@evil.example",
            "http://localhost:8000/path",
            "http://localhost/?token=x",
            "ftp://localhost",
            "http://user:secret@localhost",
        ):
            with self.subTest(address=address), self.assertRaises(ValueError):
                loopback_url(address)

    def test_exact_reference_passes(self):
        self.assertEqual(
            verify_http_recommendations(self.payload, self.expected, 17), 0.0
        )

    def test_reordered_candidate_rejected(self):
        self.payload["recommendations"][0]["movie_id"] = 500
        with self.assertRaisesRegex(ValueError, "ordering differs"):
            verify_http_recommendations(self.payload, self.expected, 17)

    def test_score_drift_rejected(self):
        self.payload["recommendations"][0]["score"] = 0.99
        with self.assertRaisesRegex(ValueError, "scores differ"):
            verify_http_recommendations(self.payload, self.expected, 17)

    def test_internal_fields_rejected(self):
        self.payload["recommendations"][0]["ranker_score"] = 1.0
        with self.assertRaisesRegex(ValueError, "Unexpected recommendation"):
            verify_http_recommendations(self.payload, self.expected, 17)


if __name__ == "__main__":
    unittest.main()
