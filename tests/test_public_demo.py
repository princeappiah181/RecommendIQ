"""Isolated contract/API checks; fixtures are synthetic, never deployed."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from pydantic import ValidationError

from public_demo.api import create_app
from public_demo.contract import Snapshot, load_snapshot
from scripts.export_public_demo import export_snapshot


def fixture():
    return {
        "version": 1,
        "mode": "precomputed",
        "source": "verified_local_frozen_api",
        "model": {
            "source_bundle_sha256": "a" * 64,
            "bundle_version": "1.0.0",
            "training_rows": 25600164,
            "catalog_movies": 50977,
            "predictors": 64,
            "candidate_budget": 200,
            "retrieval_policy": "rrf_dot_popularity_cosine",
            "ranking_policy": "retrieval_ranker_all_users_a25",
            "retrieval_weight": 0.75,
            "ranker_weight": 0.25,
            "query_timestamp": 1538551306,
        },
        "profiles": [
            {
                "profile": profile,
                "personalized": profile == "warm",
                "candidate_count": 200,
                "recommendations": [
                    {
                        "rank": rank,
                        "title": f"Test movie {rank}",
                        "genres": "Drama",
                        "retrieval_rank": rank + 1,
                        "score": 1 - rank / 100,
                    }
                    for rank in range(1, 21)
                ],
            }
            for profile in ("warm", "cold", "unseen")
        ],
    }


class PublicDemoTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = Snapshot.model_validate(fixture())
        self.client = TestClient(create_app(self.snapshot))
        self.addCleanup(self.client.close)

    def test_ready(self):
        self.assertEqual(
            self.client.get("/health/ready").json(),
            {"status": "ready", "mode": "precomputed"},
        )

    def test_model(self):
        self.assertEqual(self.client.get("/v1/model").json()["predictors"], 64)

    def test_all_profiles_and_top_k(self):
        for profile in ("warm", "cold", "unseen"):
            with self.subTest(profile=profile):
                larger = self.client.get(
                    "/v1/recommendations",
                    params={"profile": profile, "top_k": 20},
                ).json()
                smaller = self.client.get(
                    "/v1/recommendations",
                    params={"profile": profile, "top_k": 10},
                ).json()
                self.assertEqual(len(larger["recommendations"]), 20)
                self.assertEqual(
                    smaller["recommendations"], larger["recommendations"][:10]
                )
                self.assertEqual(larger["personalized"], profile == "warm")
                self.assertNotIn("user_id", larger)

    def test_invalid_requests(self):
        for params in (
            {"profile": "3799"},
            {"profile": "arbitrary"},
            {"profile": "warm", "top_k": 0},
            {"profile": "warm", "top_k": 21},
            {"profile": "warm", "top_k": "bad"},
        ):
            with self.subTest(params=params):
                self.assertEqual(
                    self.client.get("/v1/recommendations", params=params).status_code,
                    422,
                )

    def test_extra_private_fields_rejected(self):
        data = fixture()
        data["profiles"][0]["user_id"] = 123
        with self.assertRaises(ValidationError):
            Snapshot.model_validate(data)
        data = fixture()
        data["profiles"][0]["recommendations"][0]["ranker_score"] = 2
        with self.assertRaises(ValidationError):
            Snapshot.model_validate(data)

    def test_duplicate_and_routing_rejected(self):
        data = fixture()
        data["profiles"][0]["recommendations"][0]["retrieval_rank"] = 3
        with self.assertRaises(ValidationError):
            Snapshot.model_validate(data)
        data = fixture()
        data["profiles"][2]["personalized"] = True
        with self.assertRaises(ValidationError):
            Snapshot.model_validate(data)

    def test_missing_profile_and_nonfinite_rejected(self):
        data = fixture()
        data["profiles"].pop()
        with self.assertRaises(ValidationError):
            Snapshot.model_validate(data)
        data = fixture()
        data["profiles"][0]["recommendations"][0]["score"] = float("nan")
        with self.assertRaises(ValidationError):
            Snapshot.model_validate(data)

    def test_digest_pin(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "snapshot.json"
            raw = json.dumps(fixture()).encode("utf-8")
            path.write_bytes(raw)
            digest = sha256(raw).hexdigest()
            self.assertEqual(load_snapshot(path, digest), self.snapshot)
            path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_snapshot(path, digest)

    def test_export_uses_verified_model_and_no_ids(self):
        class MockClient:
            def verify_model(self):
                public = fixture()["model"]
                return SimpleNamespace(
                    bundle_manifest_sha256=public["source_bundle_sha256"],
                    bundle_version=public["bundle_version"],
                    training_rows=public["training_rows"],
                    training_catalog_movies=public["catalog_movies"],
                    predictor_count=public["predictors"],
                    candidate_budget=public["candidate_budget"],
                    retrieval_policy=public["retrieval_policy"],
                    ranking_policy=public["ranking_policy"],
                    retrieval_weight=public["retrieval_weight"],
                    ranker_weight=public["ranker_weight"],
                    query_timestamp=public["query_timestamp"],
                )

            def recommend(self, user_id, top_k, _model):
                rows = fixture()["profiles"][0]["recommendations"][:top_k]
                return SimpleNamespace(
                    response=SimpleNamespace(
                        user_id=user_id,
                        user_is_cold=user_id != 3799,
                        retrieval_personalized=user_id == 3799,
                        candidate_count=200,
                        recommendations=[SimpleNamespace(**row) for row in rows],
                    )
                )

        result = export_snapshot(MockClient())
        self.assertEqual(len(result.profiles), 3)
        public_json = result.model_dump_json()
        self.assertNotIn("user_id", public_json)
        self.assertNotIn("3799", public_json)
        self.assertNotIn("200949", public_json)
        self.assertNotIn("inference_ms", public_json)
        self.assertNotIn("movie_id", public_json)

    def test_export_rejects_different_repeat(self):
        class MockClient:
            def verify_model(self):
                public = fixture()["model"]
                return SimpleNamespace(
                    bundle_manifest_sha256=public["source_bundle_sha256"],
                    bundle_version=public["bundle_version"],
                    training_rows=public["training_rows"],
                    training_catalog_movies=public["catalog_movies"],
                    predictor_count=public["predictors"],
                    candidate_budget=public["candidate_budget"],
                    retrieval_policy=public["retrieval_policy"],
                    ranking_policy=public["ranking_policy"],
                    retrieval_weight=public["retrieval_weight"],
                    ranker_weight=public["ranker_weight"],
                    query_timestamp=public["query_timestamp"],
                )

            calls = 0

            def recommend(self, user_id, top_k, _model):
                self.calls += 1
                rows = fixture()["profiles"][0]["recommendations"][:top_k]
                if self.calls == 2:
                    rows[0]["score"] = 0.50
                return SimpleNamespace(
                    response=SimpleNamespace(
                        user_is_cold=user_id != 3799,
                        retrieval_personalized=user_id == 3799,
                        candidate_count=200,
                        recommendations=[SimpleNamespace(**row) for row in rows],
                    )
                )

        with self.assertRaisesRegex(ValueError, "parity"):
            export_snapshot(MockClient())


if __name__ == "__main__":
    unittest.main()
