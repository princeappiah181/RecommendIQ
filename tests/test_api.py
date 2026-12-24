"""Real FastAPI HTTP contract tests with a small deterministic injected engine."""

import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import create_app
from api.schemas import RANKING_POLICY, RETRIEVAL_POLICY
from api.settings import APISettings

PIN = "a" * 64
SECRET = "local-test-secret-key"
TIMESTAMP = 1538551306


class FakeEngine:
    def __init__(self, pin=PIN):
        self.provenance = {
            "portable": True,
            "bundle_version": "1.0.0",
            "bundle_manifest_sha256": pin,
            "train_max_timestamp": TIMESTAMP - 1,
            "training_rows": 25600164,
            "training_catalog_movies": 50977,
        }
        self.created_on = threading.get_ident()
        self.called_on = []
        self.closed_on = None
        self.opened = threading.Event()
        self.release = threading.Event()
        self.fail_next = False
        self.invalid_next = False
        self.block_next = False

    def close(self):
        self.closed_on = threading.get_ident()

    def recommend(self, user_id, top_k):
        self.called_on.append(threading.get_ident())
        if self.block_next:
            self.block_next = False
            self.opened.set()
            if not self.release.wait(5):
                raise RuntimeError("Test synchronization timed out")
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("/private/model/location sensitive failure")
        count = 0 if user_id == 3 else 200
        items = tuple(
            SimpleNamespace(
                movie_id=1000 + rank,
                title=f"Movie {rank}",
                genres="Drama",
                rank=rank,
                retrieval_rank=rank,
                score=1.0 - rank / 201.0,
                ranker_score=-4.0,
            )
            for rank in range(1, min(top_k, count) + 1)
        )
        invalid = self.invalid_next
        self.invalid_next = False
        return SimpleNamespace(
            user_id=user_id,
            requested_top_k=top_k,
            candidate_count=count,
            user_is_cold=user_id > 200948,
            retrieval_personalized=user_id <= 200948,
            retrieval_policy=RETRIEVAL_POLICY,
            ranking_policy="invalid" if invalid else RANKING_POLICY,
            query_timestamp=TIMESTAMP,
            recommendations=items,
            elapsed_ms=56.0,
            training_seen_movies=12,
        )


class APITests(unittest.TestCase):
    def setUp(self):
        self.engines = []
        self.factory_args = []

    def factory(self, directory, pin):
        self.factory_args.append((directory, pin))
        engine = FakeEngine(pin)
        self.engines.append(engine)
        return engine

    def application(self, api_key=None):
        return create_app(
            APISettings(Path("/local/bundle"), PIN, api_key), self.factory
        )

    def test_settings_requires_pin_and_hides_secret(self):
        with self.assertRaises(ValueError):
            APISettings(Path("/local/bundle"), "")
        with self.assertRaises(ValueError):
            APISettings(Path("/local/bundle"), PIN, "short")
        with patch.dict(
            os.environ,
            {
                "RECOMMENDIQ_BUNDLE_DIR": "/local/bundle",
                "RECOMMENDIQ_BUNDLE_SHA256": PIN,
                "RECOMMENDIQ_API_KEY": SECRET,
            },
        ):
            settings = APISettings.from_env()
        self.assertEqual(settings.bundle_directory, Path("/local/bundle"))
        self.assertEqual(settings.bundle_manifest_sha256, PIN)
        self.assertNotIn(SECRET, repr(settings))

    def test_liveness_and_readiness_without_startup(self):
        client = TestClient(self.application())
        self.assertEqual(client.get("/health/live").status_code, 200)
        self.assertEqual(client.get("/health/ready").status_code, 503)
        self.assertEqual(client.get("/v1/model").status_code, 503)
        client.close()

    def test_lifespan_uses_one_engine_and_one_worker_thread(self):
        with TestClient(self.application()) as client:
            self.assertEqual(client.get("/health/live").json(), {"status": "alive"})
            self.assertEqual(client.get("/health/ready").json()["status"], "ready")
            for user in (3799, 200949):
                response = client.post("/v1/recommendations", json={"user_id": user})
                self.assertEqual(response.status_code, 200)
            self.assertEqual(len(self.engines), 1)
            self.assertEqual(self.factory_args, [(Path("/local/bundle"), PIN)])
            self.assertIsNone(self.engines[0].closed_on)
        engine = self.engines[0]
        self.assertEqual(engine.called_on, [engine.created_on] * 2)
        self.assertEqual(engine.closed_on, engine.created_on)

    def test_startup_mismatched_pin_closes_engine(self):
        engine = FakeEngine("b" * 64)
        app = create_app(APISettings(Path("/local/bundle"), PIN), lambda *_args: engine)
        with (
            self.assertRaisesRegex(ValueError, "pinned portable bundle"),
            TestClient(app),
        ):
            self.fail("Startup must fail")
        self.assertIsNotNone(engine.closed_on)

    def test_model_metadata(self):
        with TestClient(self.application()) as client:
            response = client.get("/v1/model")
            self.assertEqual(response.status_code, 200)
            document = response.json()
            self.assertEqual(document["bundle_manifest_sha256"], PIN)
            self.assertEqual(document["predictor_count"], 64)
            self.assertEqual(document["candidate_budget"], 200)
            self.assertEqual(document["query_timestamp"], TIMESTAMP)
            self.assertEqual(document["ranking_policy"], RANKING_POLICY)
            self.assertEqual(document["ranker_weight"], 0.25)
            self.assertNotIn("bundle_directory", document)

    def test_warm_cold_top_k_and_empty_responses(self):
        with TestClient(self.application()) as client:
            warm = client.post("/v1/recommendations", json={"user_id": 3799}).json()
            cold = client.post(
                "/v1/recommendations", json={"user_id": 200949, "top_k": 200}
            ).json()
            empty = client.post(
                "/v1/recommendations", json={"user_id": 3, "top_k": 10}
            ).json()
            self.assertEqual(warm["returned_count"], 10)
            self.assertFalse(warm["user_is_cold"])
            self.assertTrue(warm["retrieval_personalized"])
            self.assertEqual(cold["returned_count"], 200)
            self.assertTrue(cold["user_is_cold"])
            self.assertFalse(cold["retrieval_personalized"])
            self.assertEqual(empty["candidate_count"], 0)
            self.assertEqual(empty["recommendations"], [])
            self.assertEqual(
                [item["rank"] for item in warm["recommendations"]], list(range(1, 11))
            )
            self.assertNotIn("training_seen_movies", warm)
            self.assertNotIn("ranker_score", warm["recommendations"][0])

    def test_request_validation_rejects_invalid_and_extra_fields(self):
        invalid = [
            {},
            {"user_id": 0},
            {"user_id": -1},
            {"user_id": True},
            {"user_id": "1"},
            {"user_id": 1.5},
            {"user_id": 2**31},
            {"user_id": 1, "top_k": 0},
            {"user_id": 1, "top_k": 201},
            {"user_id": 1, "top_k": "10"},
            {"user_id": 1, "top_k": False},
            {"user_id": 1, "extra": "private-input"},
        ]
        with TestClient(self.application()) as client:
            for payload in invalid:
                with self.subTest(payload=payload):
                    response = client.post("/v1/recommendations", json=payload)
                    self.assertEqual(response.status_code, 422)
                    self.assertNotIn("private-input", response.text)
                    self.assertEqual(
                        response.headers["X-Request-ID"], response.json()["request_id"]
                    )
            self.assertEqual(self.engines[0].called_on, [])

    def test_api_key_protects_inference_and_model(self):
        with TestClient(self.application(SECRET)) as client:
            self.assertEqual(client.get("/health/ready").status_code, 200)
            self.assertEqual(client.get("/v1/model").status_code, 401)
            payload = {"user_id": 3799, "top_k": 5}
            self.assertEqual(
                client.post("/v1/recommendations", json=payload).status_code, 401
            )
            self.assertEqual(
                client.post(
                    "/v1/recommendations",
                    json=payload,
                    headers={"X-API-Key": "incorrect"},
                ).status_code,
                401,
            )
            self.assertEqual(
                client.post(
                    "/v1/recommendations", json=payload, headers={"X-API-Key": SECRET}
                ).status_code,
                200,
            )
            self.assertEqual(
                client.get("/v1/model", headers={"X-API-Key": SECRET}).status_code,
                200,
            )
            self.assertEqual(len(self.engines[0].called_on), 1)

    def test_request_ids_and_no_store_header(self):
        with TestClient(self.application()) as client:
            first = client.post("/v1/recommendations", json={"user_id": 1})
            second = client.post("/v1/recommendations", json={"user_id": 1})
            self.assertEqual(first.headers["X-Request-ID"], first.json()["request_id"])
            self.assertNotEqual(first.json()["request_id"], second.json()["request_id"])
            self.assertEqual(first.headers["Cache-Control"], "no-store")

    def test_internal_failure_is_sanitized_and_slot_released(self):
        with TestClient(self.application()) as client:
            self.engines[0].fail_next = True
            failure = client.post("/v1/recommendations", json={"user_id": 1})
            self.assertEqual(failure.status_code, 500)
            self.assertNotIn("/private/model/location", failure.text)
            self.assertEqual(
                failure.json()["detail"], "Recommendation inference failed."
            )
            self.assertEqual(
                client.post("/v1/recommendations", json={"user_id": 1}).status_code, 200
            )

    def test_output_contract_rejects_changed_policy(self):
        with TestClient(self.application()) as client:
            self.engines[0].invalid_next = True
            response = client.post("/v1/recommendations", json={"user_id": 1})
            self.assertEqual(response.status_code, 500)
            self.assertEqual(
                client.post("/v1/recommendations", json={"user_id": 1}).status_code, 200
            )

    def test_busy_request_fails_fast_while_health_stays_ready(self):
        with TestClient(self.application()) as client:
            engine = self.engines[0]
            engine.block_next = True
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(
                    client.post, "/v1/recommendations", json={"user_id": 1}
                )
                try:
                    self.assertTrue(engine.opened.wait(3))
                    busy = client.post("/v1/recommendations", json={"user_id": 2})
                    self.assertEqual(busy.status_code, 503)
                    self.assertEqual(busy.headers["Retry-After"], "1")
                    self.assertEqual(client.get("/health/ready").status_code, 200)
                finally:
                    engine.release.set()
                self.assertEqual(pending.result(timeout=5).status_code, 200)
            self.assertEqual(
                client.post("/v1/recommendations", json={"user_id": 2}).status_code, 200
            )

    def test_openapi_contract_available(self):
        with TestClient(self.application()) as client:
            response = client.get("/openapi.json")
            self.assertEqual(response.status_code, 200)
            self.assertIn("/v1/recommendations", response.json()["paths"])
            self.assertIn("post", response.json()["paths"]["/v1/recommendations"])


if __name__ == "__main__":
    unittest.main()
