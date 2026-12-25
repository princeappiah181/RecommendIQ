"""Detector and frozen input contract tests, independent of project data."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.monitoring.drift import (
    MIN_USERS,
    align_candidates,
    compare_histogram,
    compare_window,
    digest,
    drift_status,
    fit_histogram,
    fit_reference,
    histogram_counts,
    parquet_arrays,
    psi,
    split_users,
    verify_artifact,
)


class HistogramTests(unittest.TestCase):
    def test_identity_and_size_invariance(self):
        self.assertEqual(psi([1, 3, 0], [1, 3, 0]), 0.0)
        self.assertEqual(psi([1, 3, 0], [10, 30, 0]), 0.0)

    def test_invalid_counts_rejected(self):
        for invalid in ([0, 0], [-1, 3], [float("nan"), 2], [1, 2, 3]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                psi([1, 2], invalid)

    def test_categorical_unknown_and_constant(self):
        definition = fit_histogram([0, 0, 0, 0])
        self.assertEqual(definition["kind"], "categorical")
        np.testing.assert_array_equal(histogram_counts([0, 1, -1], definition), [1, 2])
        result = compare_histogram([1, 1], definition)
        self.assertEqual(result["status"], "alert")
        self.assertEqual(result["unknown_category_fraction"], 1.0)
        self.assertEqual(result["out_of_reference_range_fraction"], 1.0)

    def test_quantile_shift(self):
        vector = np.arange(1000, dtype=np.float64)
        definition = fit_histogram(vector)
        self.assertEqual(definition["kind"], "quantile")
        self.assertEqual(sum(definition["counts"]), len(vector))
        self.assertEqual(compare_histogram(vector, definition)["psi"], 0.0)
        self.assertEqual(
            compare_histogram(vector + 1000, definition)["status"], "alert"
        )

    def test_heavily_tied_quantiles_retain_overflow_bins(self):
        vector = np.concatenate([np.zeros(1000), np.arange(1, 22)])
        definition = fit_histogram(vector)
        self.assertEqual(definition["kind"], "quantile")
        self.assertEqual(compare_histogram(vector, definition)["psi"], 0.0)
        self.assertEqual(
            compare_histogram(np.full(100, 30), definition)["status"], "alert"
        )

    def test_threshold_boundaries(self):
        self.assertEqual(drift_status(0.099), "stable")
        self.assertEqual(drift_status(0.10), "warning")
        self.assertEqual(drift_status(0.25), "alert")

    def test_nonfinite_and_empty_rejected(self):
        for values in ([], [np.nan], [np.inf], [[1, 2]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                fit_histogram(values)


class CohortTests(unittest.TestCase):
    @staticmethod
    def dataset():
        users = np.repeat(np.arange(4 * MIN_USERS + 4), 2)
        cold = (users >= 2 * MIN_USERS + 2).astype(np.uint8)
        columns = {
            "user_is_cold": cold,
            "ranker_score": np.tile([0.0, 1.0], len(users) // 2),
        }
        return users, cold, columns

    def test_repeatable_disjoint_stratified_users(self):
        users, cold, _ = self.dataset()
        reference, holdout = split_users(users, cold)
        np.testing.assert_array_equal(reference, split_users(users, cold)[0])
        self.assertTrue(np.all(reference ^ holdout))
        self.assertEqual(np.intersect1d(users[reference], users[holdout]).size, 0)
        for flag in (0, 1):
            self.assertEqual(
                np.count_nonzero(reference & (cold == flag)), 2 * (MIN_USERS + 1)
            )

    def test_invalid_cohort_rejected(self):
        users, cold, _ = self.dataset()
        cold[0] = 1
        with self.assertRaisesRegex(ValueError, "multiple cohorts"):
            split_users(users, cold)

    def test_insufficient_reference_rejected(self):
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            split_users([1, 2], [0, 1])

    def test_mix_shift_and_sparse_cohort(self):
        users, cold, columns = self.dataset()
        ref, holdout = split_users(users, cold)
        baseline = fit_reference(columns, users, cold, ref)
        identity = compare_window(columns, users, cold, ref, baseline)
        self.assertTrue(all(m["psi"] == 0 for m in identity["all"]["metrics"].values()))
        normal = compare_window(columns, users, cold, holdout, baseline)
        shifted = compare_window(
            columns, users, cold, holdout, baseline, {"ranker_score": 100}
        )
        self.assertEqual(shifted["all"]["metrics"]["ranker_score"]["status"], "alert")
        mix = compare_window(columns, users, cold, holdout & (cold == 1), baseline)
        self.assertEqual(mix["all"]["metrics"]["user_is_cold"]["status"], "alert")
        self.assertEqual(mix["warm"]["status"], "insufficient_users")
        self.assertEqual(mix["cold"], normal["cold"])


class ArtifactTests(unittest.TestCase):
    @staticmethod
    def arrays():
        return {
            "userId": np.array([1, 1, 2, 2]),
            "movieId": np.array([9, 8, 9, 7]),
            "timestamp": np.full(4, 100),
            "retrieval_rank": np.array([1, 2, 1, 2]),
            "user_is_cold": np.array([0, 0, 1, 1]),
        }

    def test_alignment_by_key_not_row_order(self):
        left = self.arrays()
        right = {name: value[::-1] for name, value in left.items()}
        a, b = align_candidates(left, right, 2, 100, 2)
        np.testing.assert_array_equal(left["movieId"][a], right["movieId"][b])

    def test_alignment_rejects_corrupt_keys_and_duplicates(self):
        left = self.arrays()
        right = self.arrays()
        right["movieId"][0] = 7
        with self.assertRaisesRegex(ValueError, "keys"):
            align_candidates(left, right, 2, 100, 2)
        right["movieId"][0] = 8
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            align_candidates(left, right, 2, 100, 2)

    def test_alignment_rejects_invalid_rank_or_boundary(self):
        left = self.arrays()
        with self.assertRaisesRegex(ValueError, "inventory"):
            align_candidates(left, left, 2, 99, 2)
        left["retrieval_rank"][1] = 1
        with self.assertRaisesRegex(ValueError, "inventory"):
            align_candidates(left, left, 2, 100, 2)

    def test_parquet_contract_rejects_extra_target(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "data.parquet"
            pq.write_table(pa.table({"feature": [1, 2], "rating": [3, 4]}), path)
            with self.assertRaisesRegex(ValueError, "Unexpected columns"):
                parquet_arrays(path, ("feature",), ("feature",))

    def test_manifest_integrity(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            path = directory / "data.parquet"
            pq.write_table(pa.table({"feature": [1, 2]}), path)
            document = {
                "artifact": path.name,
                "sha": digest(path),
                "size": path.stat().st_size,
            }
            manifest = directory / "manifest.json"
            report = directory / "report.json"
            manifest.write_text(json.dumps(document), encoding="utf-8")
            report.write_bytes(manifest.read_bytes())
            _, verified, _ = verify_artifact(
                directory, report, path.name, "sha", "size"
            )
            self.assertEqual(verified, path)
            arrays = parquet_arrays(path, ("feature",), ("feature",))
            np.testing.assert_array_equal(arrays["feature"], [1, 2])
            path.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "content or size"):
                verify_artifact(directory, report, path.name, "sha", "size")


if __name__ == "__main__":
    unittest.main()
