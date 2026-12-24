"""Offline retrieval metrics using only observed held-out positive interactions."""

from collections.abc import Iterable
from typing import Any

import numpy as np


class RetrievalAccumulator:
    """Aggregate per-query results without retaining a full candidate matrix."""

    def __init__(self, cutoffs: tuple[int, ...], catalog: np.ndarray) -> None:
        self.cutoffs = cutoffs
        self.catalog = catalog
        self.catalog_set = set(map(int, catalog))
        self.coverage = {k: set() for k in cutoffs}
        self.query_count = 0
        self.cold_count = 0
        self.eligible = {name: 0 for name in ("all", "warm", "cold")}
        self.all_novel_eligible = 0
        self.known_positives = 0
        self.all_novel_positives = 0
        self.sums = {
            k: {
                "hits": 0,
                "all_recall_sum": 0.0,
                "recall": dict.fromkeys(self.eligible, 0.0),
                "hit_rate": dict.fromkeys(self.eligible, 0.0),
                "candidate_count": 0,
            }
            for k in cutoffs
        }

    def update(
        self,
        recommendations: Iterable[int],
        known_positive: set[int],
        novel_positive: set[int],
        *,
        seen: set[int],
        cold: bool,
    ) -> None:
        """Count observed positives; unknown items are not labeled negatives."""
        items = [int(item) for item in recommendations]
        if len(items) != len(set(items)) or set(items) & seen:
            raise ValueError("Recommendations must be unique and exclude seen movies.")
        if not set(items) <= self.catalog_set:
            raise ValueError(
                "Recommendations contain movies outside the training catalog."
            )
        if known_positive != novel_positive & self.catalog_set or novel_positive & seen:
            raise ValueError("Invalid novel positive ground truth.")
        self.query_count += 1
        self.cold_count += int(cold)
        cohort = "cold" if cold else "warm"
        self.known_positives += len(known_positive)
        self.all_novel_positives += len(novel_positive)
        self.all_novel_eligible += bool(novel_positive)
        if known_positive:
            for group in ("all", cohort):
                self.eligible[group] += 1
        for k in self.cutoffs:
            top = items[:k]
            stats = self.sums[k]
            self.coverage[k].update(top)
            stats["candidate_count"] += len(top)
            hits = len(known_positive.intersection(top))
            stats["hits"] += hits
            if novel_positive:
                stats["all_recall_sum"] += hits / len(novel_positive)
            if known_positive:
                for group in ("all", cohort):
                    stats["recall"][group] += hits / len(known_positive)
                    stats["hit_rate"][group] += int(hits > 0)

    def report(self) -> dict[str, Any]:
        """Report common eligible cohorts and two explicitly distinct denominators."""

        def divide(numerator: float, denominator: int) -> float | None:
            return numerator / denominator if denominator else None

        return {
            "query_users": self.query_count,
            "cold_query_users": self.cold_count,
            "known_positive_eligible_users": self.eligible,
            "all_novel_positive_eligible_users": self.all_novel_eligible,
            "known_novel_positive_pairs": self.known_positives,
            "all_novel_positive_pairs": self.all_novel_positives,
            "catalog_reachable_positive_fraction": divide(
                self.known_positives, self.all_novel_positives
            ),
            "metrics": {
                str(k): {
                    "recall_known_macro": divide(
                        stats["recall"]["all"], self.eligible["all"]
                    ),
                    "recall_known_micro": divide(stats["hits"], self.known_positives),
                    "recall_all_novel_macro": divide(
                        stats["all_recall_sum"], self.all_novel_eligible
                    ),
                    "recall_all_novel_micro": divide(
                        stats["hits"], self.all_novel_positives
                    ),
                    "hit_rate_known": divide(
                        stats["hit_rate"]["all"], self.eligible["all"]
                    ),
                    "warm_recall_known": divide(
                        stats["recall"]["warm"], self.eligible["warm"]
                    ),
                    "cold_recall_known": divide(
                        stats["recall"]["cold"], self.eligible["cold"]
                    ),
                    "catalog_coverage": divide(
                        len(self.coverage[k]), len(self.catalog)
                    ),
                    "unique_recommended_movies": len(self.coverage[k]),
                    "mean_candidates": divide(
                        stats["candidate_count"], self.query_count
                    ),
                }
                for k, stats in self.sums.items()
            },
        }
