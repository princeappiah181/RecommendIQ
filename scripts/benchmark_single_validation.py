"""Benchmark affinity materialization with one validation per batch."""

import argparse
import json
from time import perf_counter
from unittest.mock import patch

import scripts.benchmark_affinity as benchmark
import src.features.optimized_affinity as optimized


def run_experiment(sample_percentage, user_buckets, order):
    """Evaluate deferred batch validation."""

    metrics = {
        "implementation": "single_batch_validation",
        "validation_calls": 0,
        "deferred_validation_calls": 0,
        "validation_seconds": 0.0,
    }

    original_build = optimized.build_training_affinity_batch
    original_validate = optimized.validate_affinity_batch
    original_materializer = optimized.materialize_training_affinity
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
        """Defer the build-stage check to the export stage."""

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

    def single_validation_materializer(
        connection,
        config,
        optimization_config,
        output_directory,
    ):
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
        ):
            inventory = original_materializer(
                connection,
                config,
                optimization_config,
                output_directory,
            )

        expected = optimization_config["batching"]["affinity_user_buckets"]

        if metrics["validation_calls"] != expected:
            raise RuntimeError("Unexpected number of completed validations.")

        if metrics["deferred_validation_calls"] != expected:
            raise RuntimeError("Unexpected number of deferred validations.")

        return inventory

    def write_experimental_report(report, destination):
        report.update(metrics)

        report["validation_seconds"] = round(report["validation_seconds"], 4)

        destination = (
            destination.parent / "affinity_single_validation" / destination.name
        )

        original_writer(report, destination)

        print(f"\nExperimental report saved: {destination}")

    with (
        patch.object(
            benchmark,
            "materialize_training_affinity",
            single_validation_materializer,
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
        "--order",
        choices=["reference-first", "optimized-first"],
        default="reference-first",
    )

    args = parser.parse_args()

    report = run_experiment(
        args.sample_percentage,
        args.user_buckets,
        args.order,
    )

    print(json.dumps(report, indent=2, allow_nan=False))

    if report["status"] != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
