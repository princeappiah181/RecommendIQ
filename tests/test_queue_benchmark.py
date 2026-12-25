"""Verify fixed-budget comparison and server-counter acceptance gates."""

import unittest
from copy import deepcopy

from scripts.benchmark_queued_container import (
    acceptance,
    compare_aggregates,
    counter_delta,
)


def row(level, successes):
    return {
        "concurrency": level,
        "attempts": 192,
        "successes": successes,
        "busy_503": 192 - successes,
        "success_rate": successes / 192,
        "unexpected_failures": 0,
        "health_failures": 0,
        "accepted_requests_per_second": 15.0,
        "successful_http_latency_ms": {"p95": 70.0},
    }


class QueueBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.base = [row(n, 192 // n) for n in (1, 2, 4, 8, 16)]
        self.queued = [row(n, 192 if n <= 8 else 96) for n in (1, 2, 4, 8, 16)]
        self.smoke = {"successes": 16}
        self.counters = {
            "started": 896,
            "completed": 896,
            "queue_full": 96,
            "queue_timeout": 0,
            "cancelled_wait": 0,
        }

    def check(self, candidate=None, counters=None, peak=7):
        return acceptance(
            self.queued if candidate is None else candidate,
            self.smoke,
            self.smoke,
            self.counters if counters is None else counters,
            peak,
        )

    def test_comparison_uses_percentage_points(self):
        results = compare_aggregates(self.base, self.queued)
        self.assertEqual(results[3]["success_rate_gain_percentage_points"], 87.5)
        self.assertEqual(results[4]["success_rate_gain_percentage_points"], 43.75)

    def test_qualifying_results(self):
        self.assertTrue(all(self.check().values()))

    def test_missing_success_at_8_fails(self):
        candidate = deepcopy(self.queued)
        candidate[3] = row(8, 191)
        self.assertFalse(
            self.check(candidate)["all_requests_accepted_through_concurrency_8"]
        )

    def test_counter_mismatch_fails(self):
        counters = self.counters | {"completed": 895}
        self.assertFalse(self.check(counters=counters)["server_counters_reconcile"])

    def test_queue_not_exercised_fails(self):
        self.assertFalse(self.check(peak=6)["queue_capacity_respected_and_exercised"])

    def test_counter_delta_rejects_restart(self):
        with self.assertRaises(ValueError):
            counter_delta(self.counters, dict.fromkeys(self.counters, 0))


if __name__ == "__main__":
    unittest.main()
