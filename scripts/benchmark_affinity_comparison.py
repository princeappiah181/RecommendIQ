"""Benchmark independent affinity comparison bucket configurations."""

import argparse
import json
from statistics import median
from time import perf_counter
from unittest.mock import patch

import scripts.benchmark_affinity as benchmark
from src.features.resources import peak_memory_mib


def run_experiment(sample_percentage, user_buckets):
    """Compare different validation bucket counts on identical outputs."""

    original_compare = benchmark.compare_affinity_features
    original_writer = benchmark.write_report

    trials = []
    configurations = (4, 8, 16, 32)

    def compare_configurations(
        connection,
        materialization_buckets,
        relative_tolerance,
        absolute_tolerance,
    ):
        results = []

        # Evaluate both orders to reduce execution-order bias.
        for repetition, order in enumerate(
            (configurations, configurations[::-1]),
            start=1,
        ):
            for comparison_buckets in order:
                started = perf_counter()

                result = original_compare(
                    connection,
                    comparison_buckets,
                    relative_tolerance,
                    absolute_tolerance,
                )

                elapsed = perf_counter() - started

                trial = {
                    "repetition": repetition,
                    "materialization_buckets": materialization_buckets,
                    "comparison_buckets": comparison_buckets,
                    "comparison_seconds": round(elapsed, 4),
                    "compared_rows": result["compared_rows"],
                    "feature_mismatches": result["feature_mismatches"],
                    "original_value_mismatches": (result["original_value_mismatches"]),
                    "maximum_absolute_difference": (
                        result["maximum_absolute_difference"]
                    ),
                    "process_peak_memory_mib": round(peak_memory_mib(), 4),
                    "equivalence_passed": result["passed"],
                }

                trials.append(trial)

                print(
                    f"Trial {repetition} | "
                    f"Comparison buckets: {comparison_buckets:2d} | "
                    f"Time: {elapsed:.4f}s | "
                    f"Equivalence: {result['passed']}"
                )

                if not result["passed"]:
                    raise RuntimeError("Comparison equivalence failed.")

                results.append(result)

        return results[0]

    def write_experimental_report(report, destination):
        report["implementation"] = "independent_comparison_buckets"
        report["comparison_trials"] = trials

        report["comparison_timing_note"] = (
            "Top-level comparison_seconds includes all trials. "
            "Individual trial times and medians should be used "
            "for performance comparisons."
        )

        summary = []

        for buckets in configurations:
            selected = [
                trial for trial in trials if trial["comparison_buckets"] == buckets
            ]

            if not selected:
                continue

            summary.append(
                {
                    "comparison_buckets": buckets,
                    "repetitions": len(selected),
                    "median_seconds": median(
                        trial["comparison_seconds"] for trial in selected
                    ),
                    "equivalence_passed": all(
                        trial["equivalence_passed"] for trial in selected
                    ),
                }
            )

        report["comparison_summary"] = summary

        destination = destination.parent / "affinity_comparison" / destination.name

        original_writer(report, destination)

        print(f"\nComparison report saved: {destination}")

    with (
        patch.object(
            benchmark,
            "compare_affinity_features",
            compare_configurations,
        ),
        patch.object(
            benchmark,
            "write_report",
            write_experimental_report,
        ),
    ):
        return benchmark.run_benchmark(
            sample_percentage,
            user_buckets,
            "reference-first",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--sample-percentage",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--user-buckets",
        type=int,
        default=32,
    )

    args = parser.parse_args()

    report = run_experiment(
        args.sample_percentage,
        args.user_buckets,
    )

    print(
        json.dumps(
            report.get("comparison_summary", []),
            indent=2,
        )
    )

    if report["status"] != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
