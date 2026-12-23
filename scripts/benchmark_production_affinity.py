"""Benchmark the integrated production affinity materializer."""

import argparse
import json
from functools import partial

from scripts.benchmark_affinity import run_benchmark
from src.features.history import load_feature_config
from src.features.optimized_affinity import (
    materialize_training_affinity,
)
from src.utils.config import resolve_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--sample-percentage",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--user-buckets",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--comparison-buckets",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--partition-content",
        action=argparse.BooleanOptionalAction,
        default=None,
    )

    parser.add_argument(
        "--order",
        choices=["reference-first", "optimized-first"],
        default="reference-first",
    )

    args = parser.parse_args()

    config = load_feature_config()["optimization"]
    affinity = config["affinity"]

    partition_content = (
        affinity["partition_content"]
        if args.partition_content is None
        else args.partition_content
    )

    comparison_buckets = (
        config["benchmarking"]["affinity_comparison_buckets"]
        if args.comparison_buckets is None
        else args.comparison_buckets
    )

    materializer = partial(
        materialize_training_affinity,
        partition_content=partition_content,
        single_validation=affinity["single_validation"],
    )

    report_directory = resolve_path("reports/features/benchmarks/affinity_production")

    report = run_benchmark(
        args.sample_percentage,
        args.user_buckets,
        args.order,
        materializer=materializer,
        comparison_buckets=comparison_buckets,
        report_directory=report_directory,
    )

    print(json.dumps(report, indent=2, allow_nan=False))

    if report["status"] != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
