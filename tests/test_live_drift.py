"""Tests for bounded live observation without real user data or model files."""

import sys
import unittest
from dataclasses import dataclass
from threading import RLock
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.validate_live_drift import oracle
from src.monitoring.drift import SCORE, fit_reference
from src.monitoring.live_drift import LiveDriftMonitor, ObservedEngine, RankerTap

PREDICTORS = ("user_is_cold", "value")
BUDGET = 4


@dataclass
class Result:
    candidate_count: int
    user_is_cold: bool
    scores: tuple
    elapsed_ms: float = 0.0


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Ranker:
    def predict(self, matrix):
        return matrix[:, 1] * np.float32(2.0)


class Engine:
    def __init__(self):
        self._ranker = Ranker()
        self._lock = RLock()
        self.closed = False
        self.provenance = {"portable": True}
        self.failure = False
        self.partial = False
        self.calls = []

    def recommend(self, user_id, top_k=10):
        with self._lock:
            cold = user_id % 2 == 0
            matrix = candidate_matrix(cold)
            if self.partial:
                matrix = matrix[:2]
            raw = self._ranker.predict(matrix)
            self.calls.append(top_k)
            if self.failure:
                raise RuntimeError("Synthetic failed query.")
            return Result(len(matrix), cold, tuple(raw[:top_k]))

    def close(self):
        self.closed = True


def candidate_matrix(cold):
    return np.column_stack((np.full(BUDGET, int(cold)), np.arange(BUDGET))).astype(
        np.float32
    )


def reference():
    users = np.repeat([1, 2, 3, 4], BUDGET)
    cold = (users % 2 == 0).astype(np.float32)
    value = np.tile(np.arange(BUDGET, dtype=np.float32), 4)
    return fit_reference_small(
        {"user_is_cold": cold, "value": value, "ranker_score": value * 2},
        users,
        cold,
    )


def fit_reference_small(columns, users, cold):
    # The production threshold remains 30; tiny fixture support is explicit.
    with patch("src.monitoring.drift.MIN_USERS", 1):
        return fit_reference(columns, users, cold, np.ones(len(users), dtype=bool))


def make_monitor(clock=None, capacity=4):
    return LiveDriftMonitor(
        reference(),
        PREDICTORS,
        budget=BUDGET,
        minimum_users=1,
        maximum_users=capacity,
        window_seconds=10,
        clock=clock if clock is not None else Clock(),
    )


def observe(monitor, user):
    cold = user % 2 == 0
    matrix = candidate_matrix(cold)
    plan = monitor.plan(user)
    batch = monitor.compute_bins(matrix, Ranker().predict(matrix))
    return monitor.commit(
        plan, SimpleNamespace(candidate_count=BUDGET, user_is_cold=cold), batch
    )


class MonitorTests(unittest.TestCase):
    def test_initially_insufficient_and_bounded(self):
        monitor = make_monitor()
        snapshot = monitor.snapshot()
        self.assertTrue(all(not row["ready"] for row in snapshot["cohorts"].values()))
        self.assertTrue(all(not row["metrics"] for row in snapshot["cohorts"].values()))
        self.assertEqual(snapshot["maximum_users"], 4)

    def test_cohorts_and_conservation(self):
        monitor = make_monitor()
        self.assertEqual(observe(monitor, 1), "observed")
        self.assertEqual(observe(monitor, 2), "observed")
        state = monitor.snapshot(include_counts=True)
        for cohort, users in (("all", 2), ("warm", 1), ("cold", 1)):
            item = state["cohorts"][cohort]
            self.assertEqual(item["users"], users)
            self.assertTrue(item["ready"])
            self.assertTrue(
                all(sum(x) == users * BUDGET for x in item["counts"].values())
            )
            self.assertTrue(all(x["psi"] == 0 for x in item["metrics"].values()))

    def test_deduplicate_and_anonymize(self):
        monitor = make_monitor()
        self.assertEqual(observe(monitor, 1), "observed")
        self.assertEqual(observe(monitor, 1), "duplicate")
        state = monitor.snapshot()
        self.assertEqual(state["cohorts"]["all"]["users"], 1)
        self.assertEqual(state["outcomes"]["duplicate"], 1)
        self.assertTrue(all(isinstance(token, bytes) for token in monitor.seen))
        self.assertNotIn("seen", state)
        self.assertNotIn("key", state)

    def test_capacity(self):
        monitor = make_monitor(capacity=2)
        observe(monitor, 1)
        observe(monitor, 2)
        self.assertEqual(observe(monitor, 3), "capacity")
        self.assertEqual(len(monitor.seen), 2)
        self.assertEqual(monitor.snapshot()["cohorts"]["all"]["users"], 2)

    def test_expiry_rotates_key_and_clears_window(self):
        clock = Clock()
        monitor = make_monitor(clock)
        observe(monitor, 1)
        old_key = monitor.key
        clock.now = 10
        state = monitor.snapshot()
        self.assertEqual(state["generation"], 2)
        self.assertEqual(state["cohorts"]["all"]["users"], 0)
        self.assertNotEqual(old_key, monitor.key)
        self.assertEqual(state["outcomes"]["observed"], 1)
        self.assertEqual(observe(monitor, 1), "observed")

    def test_boundary_query_dropped(self):
        clock = Clock()
        monitor = make_monitor(clock)
        plan = monitor.plan(1)
        batch = monitor.compute_bins(candidate_matrix(False), np.arange(BUDGET) * 2)
        clock.now = 10
        self.assertEqual(
            monitor.commit(
                plan, SimpleNamespace(candidate_count=BUDGET, user_is_cold=False), batch
            ),
            "boundary",
        )
        self.assertEqual(monitor.snapshot()["cohorts"]["all"]["users"], 0)

    def test_reject_float64(self):
        monitor = make_monitor()
        with self.assertRaisesRegex(ValueError, "contract"):
            monitor.compute_bins(
                candidate_matrix(False).astype(np.float64), np.ones(BUDGET)
            )

    def test_reject_mixed_flag(self):
        monitor = make_monitor()
        matrix = candidate_matrix(False)
        matrix[0, 0] = 1.0
        with self.assertRaisesRegex(ValueError, "cohort"):
            monitor.compute_bins(matrix, np.ones(BUDGET))

    def test_transaction_rejects_corrupt_histograms(self):
        monitor = make_monitor()
        plan = monitor.plan(1)
        batch = monitor.compute_bins(candidate_matrix(False), np.arange(BUDGET) * 2)
        batch.counts["warm"]["value"][0] += 1
        self.assertEqual(
            monitor.commit(
                plan, SimpleNamespace(candidate_count=BUDGET, user_is_cold=False), batch
            ),
            "capture_error",
        )
        self.assertEqual(monitor.snapshot()["cohorts"]["all"]["users"], 0)

    def test_reject_reference_corruption(self):
        baseline = reference()
        baseline["warm"]["histograms"]["value"]["counts"][0] += 1
        with self.assertRaisesRegex(ValueError, "histogram definition"):
            LiveDriftMonitor(baseline, PREDICTORS, budget=BUDGET, minimum_users=1)

    def test_score_drift_detected(self):
        monitor = make_monitor()
        matrix = candidate_matrix(False)
        batch = monitor.compute_bins(matrix, np.full(BUDGET, 999.0))
        monitor.commit(
            monitor.plan(1),
            SimpleNamespace(candidate_count=BUDGET, user_is_cold=False),
            batch,
        )
        state = monitor.snapshot()
        self.assertEqual(
            state["cohorts"]["warm"]["metrics"]["ranker_score"]["status"], "alert"
        )


class AdapterTests(unittest.TestCase):
    def test_exact_ranker_output_object(self):
        monitor = make_monitor()
        expected = np.ones(BUDGET, dtype=np.float32)
        ranker = SimpleNamespace(predict=lambda _: expected)
        tap = RankerTap(ranker, monitor)
        tap.begin(True)
        self.assertIs(tap.predict(candidate_matrix(False)), expected)
        self.assertIsNotNone(tap.end())

    def test_full_budget_despite_small_top_k(self):
        engine = Engine()
        baseline = engine.recommend(1, 1)
        adapter = ObservedEngine(engine, make_monitor())
        result = adapter.recommend(1, 1)
        self.assertEqual(result.scores, baseline.scores)
        self.assertEqual(
            adapter.monitor.snapshot()["cohorts"]["all"]["candidate_rows"], BUDGET
        )
        adapter.close()
        self.assertTrue(engine.closed)
        self.assertIsInstance(engine._ranker, Ranker)

    def test_failed_inference_not_counted(self):
        engine = Engine()
        adapter = ObservedEngine(engine, make_monitor())
        engine.failure = True
        with self.assertRaisesRegex(RuntimeError, "failed"):
            adapter.recommend(1, 1)
        self.assertEqual(adapter.monitor.snapshot()["cohorts"]["all"]["users"], 0)
        self.assertIsNone(adapter.tap.batch)
        engine.failure = False
        adapter.recommend(1, 1)
        self.assertEqual(adapter.monitor.snapshot()["cohorts"]["all"]["users"], 1)

    def test_partial_not_counted(self):
        engine = Engine()
        engine.partial = True
        adapter = ObservedEngine(engine, make_monitor())
        adapter.recommend(1, 1)
        state = adapter.monitor.snapshot()
        self.assertEqual(state["outcomes"]["partial"], 1)
        self.assertEqual(state["cohorts"]["all"]["users"], 0)

    def test_fail_open_capture_error(self):
        engine = Engine()
        baseline = engine.recommend(1, 1)
        monitor = make_monitor()
        adapter = ObservedEngine(engine, monitor)
        with patch.object(
            monitor, "compute_bins", side_effect=RuntimeError("monitor error")
        ):
            result = adapter.recommend(1, 1)
        self.assertEqual(result.scores, baseline.scores)
        self.assertEqual(monitor.snapshot()["outcomes"]["capture_error"], 1)

    def test_duplicate_not_an_extra_capture(self):
        monitor = make_monitor()
        adapter = ObservedEngine(Engine(), monitor)
        adapter.recommend(1, 1)
        with patch.object(
            monitor, "compute_bins", wraps=monitor.compute_bins
        ) as method:
            adapter.recommend(1, 2)
            method.assert_not_called()
        self.assertEqual(monitor.snapshot()["outcomes"]["duplicate"], 1)


class ReplayTests(unittest.TestCase):
    def test_oracle_keeps_integer_metadata_and_sorts_movie_ids(self):
        module = ModuleType("src.models.final_catalog_evaluation")

        def score(context, raw, timestamp):
            for vector in context.values():
                self.assertTrue(np.issubdtype(vector.dtype, np.integer))
            np.testing.assert_array_equal(context["movieId"], [10, 20])
            np.testing.assert_array_equal(raw, [0.9, 0.2])
            self.assertEqual(timestamp, 100)
            return np.array([0, 1]), np.array([1, 2]), raw

        module.score_frozen_policy = score
        replay = {
            "users": np.array([1, 1]),
            "metadata": {
                "userId": np.array([1, 1]),
                "movieId": np.array([20, 10]),
                "timestamp": np.array([100, 100]),
                "retrieval_rank": np.array([2, 1]),
            },
            "cold": np.array([0, 0], dtype=np.float32),
            "columns": {SCORE: np.array([0.2, 0.9])},
            "prior": {"query_timestamp": 100},
        }
        with patch.dict(sys.modules, {"src.models.final_catalog_evaluation": module}):
            result = oracle(replay, 1)
        np.testing.assert_array_equal(result["movieId"], [10, 20])
        np.testing.assert_array_equal(result["recommendation_rank"], [1, 2])


if __name__ == "__main__":
    unittest.main()
