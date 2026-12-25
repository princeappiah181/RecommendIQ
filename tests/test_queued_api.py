"""Deterministic queue tests, including cancellation and real HTTP composition."""

import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.queued import QueuedRuntime, create_queued_app
from api.settings import APISettings

PIN = "a" * 64


class Engine:
    def __init__(self, pin=PIN):
        self.provenance = {
            "portable": True,
            "bundle_version": "1.0.0",
            "bundle_manifest_sha256": pin,
            "train_max_timestamp": 1538551305,
            "training_rows": 25600164,
            "training_catalog_movies": 50977,
        }
        self.calls = []
        self.threads = []
        self.entered = threading.Event()
        self.resume = threading.Event()
        self.closed = False

    def recommend(self, user_id, top_k):
        self.calls.append(user_id)
        self.threads.append(threading.get_ident())
        if user_id == 1:
            self.entered.set()
            if not self.resume.wait(3):
                raise RuntimeError("Test timed out.")
        if user_id == 99:
            raise RuntimeError("Synthetic failure.")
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


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = Engine()
        self.executor = ThreadPoolExecutor(max_workers=1)
        original = SimpleNamespace(
            engine=self.engine, executor=self.executor, settings=None, info=None
        )
        self.queue = QueuedRuntime(original, max_pending=2, max_wait=0.5)

    async def asyncTearDown(self):
        self.engine.resume.set()
        self.executor.shutdown(wait=True)

    async def wait_pending(self, count):
        async with asyncio.timeout(1):
            while self.queue.pending != count:
                await asyncio.sleep(0.001)

    async def begin(self):
        task = asyncio.create_task(self.queue.recommend(1, 10))
        async with asyncio.timeout(1):
            while not self.engine.entered.is_set():
                await asyncio.sleep(0.001)
        return task

    async def test_fifo_capacity_and_overflow(self):
        active = await self.begin()
        second = asyncio.create_task(self.queue.recommend(2, 10))
        await self.wait_pending(1)
        third = asyncio.create_task(self.queue.recommend(3, 10))
        await self.wait_pending(2)
        with self.assertRaises(HTTPException) as error:
            await self.queue.recommend(4, 10)
        self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(error.exception.headers, {"Retry-After": "1"})
        self.assertEqual(self.queue.snapshot()["queue_full"], 1)
        self.engine.resume.set()
        await asyncio.gather(active, second, third)
        self.assertEqual(self.engine.calls, [1, 2, 3])
        self.assertEqual(len(set(self.engine.threads)), 1)
        self.assertEqual(self.queue.active, 0)
        self.assertEqual(self.queue.pending, 0)
        self.assertEqual(self.queue.completed, 3)
        self.assertEqual(self.queue.peak_pending, 2)

    async def test_queue_timeout_never_runs_expired_work(self):
        self.queue.max_wait = 0.03
        active = await self.begin()
        with self.assertRaises(HTTPException) as error:
            await self.queue.recommend(2, 10)
        self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(self.queue.queue_timeout, 1)
        self.assertEqual(self.queue.pending, 0)
        self.engine.resume.set()
        await active
        await self.queue.recommend(3, 10)
        self.assertEqual(self.engine.calls, [1, 3])

    async def test_cancel_waiting_frees_capacity(self):
        active = await self.begin()
        pending = asyncio.create_task(self.queue.recommend(2, 10))
        await self.wait_pending(1)
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending
        self.assertEqual(self.queue.pending, 0)
        self.assertEqual(self.queue.cancelled_wait, 1)
        self.engine.resume.set()
        await active
        await self.queue.recommend(3, 10)
        self.assertEqual(self.engine.calls, [1, 3])

    async def test_cancel_active_does_not_release_running_worker(self):
        active = await self.begin()
        active.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await active
        self.assertEqual(self.queue.active, 1)
        pending = asyncio.create_task(self.queue.recommend(2, 10))
        await self.wait_pending(1)
        self.assertEqual(self.engine.calls, [1])
        self.engine.resume.set()
        await pending
        self.assertEqual(self.engine.calls, [1, 2])
        self.assertEqual(self.queue.completed, 2)

    async def test_worker_error_does_not_strand_queue(self):
        with self.assertRaises(RuntimeError):
            await self.queue.recommend(99, 10)
        result = await self.queue.recommend(2, 10)
        self.assertEqual(result.user_id, 2)
        self.assertEqual(self.queue.completed, 2)

    async def test_queue_deadline_only_limits_waiting(self):
        self.queue.max_wait = 0.01
        active = await self.begin()
        await asyncio.sleep(0.03)
        self.assertFalse(active.done())
        self.engine.resume.set()
        await active
        self.assertEqual(self.queue.completed, 1)

    def test_invalid_limits(self):
        for capacity, wait in [(0, 1), (8, 1), (1, 0), (1, 2)]:
            with (
                self.subTest(capacity=capacity, wait=wait),
                self.assertRaises(ValueError),
            ):
                QueuedRuntime(self.queue.runtime, capacity, wait)


class QueuedHTTPTests(unittest.TestCase):
    def test_http_route_and_authorization(self):
        engine = Engine()
        settings = APISettings(Path("/local/bundle"), PIN, "local-testing-secret")
        app = create_queued_app(settings, lambda *_args: engine)
        headers = {"X-API-Key": "local-testing-secret"}
        with TestClient(app) as client:
            self.assertEqual(client.get("/health/ready").status_code, 200)
            self.assertEqual(client.get("/v1/admission").status_code, 401)
            self.assertEqual(
                client.get("/v1/model", headers=headers).json()[
                    "maximum_concurrent_inferences"
                ],
                1,
            )
            response = client.post(
                "/v1/recommendations", json={"user_id": 2}, headers=headers
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["user_id"], 2)
            state = client.get("/v1/admission", headers=headers).json()
            self.assertEqual(state["mode"], "bounded_fifo")
            self.assertEqual(state["started"], 1)
            self.assertEqual(state["completed"], 1)
            self.assertEqual(state["maximum_pending"], 7)
            self.assertEqual(state["pending"], 0)
        self.assertTrue(engine.closed)


if __name__ == "__main__":
    unittest.main()
