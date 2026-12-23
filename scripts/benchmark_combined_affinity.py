"""Evaluate combined affinity optimization strategies."""

import argparse
import json
from time import perf_counter
from unittest.mock import patch

import scripts.benchmark_affinity as benchmark
import src.features.optimized_affinity as optimized
from scripts.benchmark_partitioned_affinity import (
    run_experiment as run_partitioned,
)


def run_experiment(
    sample_percentage,
    user_buckets,
    comparison_buckets,
    partition_content,
    order,
):
    """Combine independent optimization strategies."""

    metrics = {
        "implementation": "combined_affinity_optimization",
        "physical_content_partitioning": partition_content,
        "comparison_buckets": comparison_buckets,
        "validation_calls": 0,
        "deferred_validation_calls": 0,
        "validation_seconds": 0.0,
    }

    original_build = optimized.build_training_affinity_batch
    original_validate = optimized.validate_affinity_batch
    original_compare = benchmark.compare_affinity_features
    original_writer = benchmark.write_report

    def timed_validation(connection):
        started = perf_counter()

        metrics["validation_calls"] += 1

        try:
            return original_validate(connection)
        finally:
            metrics["validation_seconds"] += perf_counter() - started

    def defer_validation(connection):
        metrics["deferred_validation_calls"] += 1

    def build_with_deferred_validation(
        connection,
        config,
        bucket,
        n_buckets,
    ):
        with patch.object(
            optimized,
            "validate_affinity_batch",
            defer_validation,
        ):
            return original_build(
                connection,
                config,
                bucket,
                n_buckets,
            )

    def independent_comparison(
        connection,
        materialization_buckets,
        relative_tolerance,
        absolute_tolerance,
    ):
        if metrics["validation_calls"] != materialization_buckets:
            raise RuntimeError("Unexpected completed validation count.")

        if metrics["deferred_validation_calls"] != materialization_buckets:
            raise RuntimeError("Unexpected deferred validation count.")

        return original_compare(
            connection,
            comparison_buckets,
            relative_tolerance,
            absolute_tolerance,
        )

    def write_combined_report(report, destination):
        report.update(metrics)

        report["validation_seconds"] = round(
            report["validation_seconds"],
            4,
        )

        directory = benchmark.resolve_path(
            "reports/features/benchmarks/affinity_combined"
        )

        destination = directory / destination.name

        original_writer(report, destination)

        print(f"\nCombined benchmark saved: {destination}")

    with (
        patch.object(
            optimized,
            "validate_affinity_batch",
            timed_validation,
        ),
        patch.object(
            optimized,
            "build_training_affinity_batch",
            build_with_deferred_validation,
        ),
        patch.object(
            benchmark,
            "compare_affinity_features",
            independent_comparison,
        ),
        patch.object(
            benchmark,
            "write_report",
            write_combined_report,
        ),
    ):
        if partition_content:
            return run_partitioned(
                sample_percentage,
                user_buckets,
                order,
            )

        return benchmark.run_benchmark(
            sample_percentage,
            user_buckets,
            order,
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
        default=4,
    )

    parser.add_argument(
        "--comparison-buckets",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--partition-content",
        action="store_true",
    )

    parser.add_argument(
        "--order",
        choices=["reference-first", "optimized-first"],
        default="reference-first",
    )

    args = parser.parse_args()

    optimized.validate_bucket(0, args.comparison_buckets)

    report = run_experiment(
        args.sample_percentage,
        args.user_buckets,
        args.comparison_buckets,
        args.partition_content,
        args.order,
    )

    print(json.dumps(report, indent=2, allow_nan=False))

    if report["status"] != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
