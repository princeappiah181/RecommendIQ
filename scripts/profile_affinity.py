"""Profile affinity pipeline stages without changing production logic."""

import argparse
import json
from contextlib import ExitStack
from functools import wraps
from time import perf_counter
from unittest.mock import patch

from scripts import benchmark_affinity as benchmark
from src.features import optimized_affinity as optimized
from src.utils.config import resolve_path


def run_profile(sample_percentage, user_buckets):
    """Measure inclusive and exclusive execution times."""

    timings = {}
    active_stack = []

    directory = resolve_path("reports/features/benchmarks/affinity_profiling")

    directory.mkdir(parents=True, exist_ok=True)

    original_write_report = benchmark.write_report

    def redirect_report(report, destination):
        """Keep diagnostic reports separate from baseline reports."""

        original_write_report(
            report,
            directory / destination.name,
        )

    def instrument(name, function):
        """Record function execution without double-counting nested calls."""

        @wraps(function)
        def measured(*args, **kwargs):
            frame = {"child_seconds": 0.0}
            active_stack.append(frame)

            started = perf_counter()

            try:
                return function(*args, **kwargs)

            finally:
                elapsed = perf_counter() - started

                active_stack.pop()

                if active_stack:
                    active_stack[-1]["child_seconds"] += elapsed

                record = timings.setdefault(
                    name,
                    {
                        "calls": 0,
                        "inclusive_seconds": 0.0,
                        "exclusive_seconds": 0.0,
                    },
                )

                record["calls"] += 1
                record["inclusive_seconds"] += elapsed

                record["exclusive_seconds"] += max(
                    0.0,
                    elapsed - frame["child_seconds"],
                )

        return measured

    optimized_functions = (
        "build_training_genre_history_batch",
        "build_training_content_batch",
        "build_affinity_features",
        "build_training_affinity_batch",
        "validate_affinity_batch",
        "export_affinity_batch",
    )

    benchmark_functions = (
        "prepare_shared_inputs",
        "materialize_training_affinity",
        "compare_affinity_features",
    )

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                benchmark,
                "write_report",
                redirect_report,
            )
        )

        for name in optimized_functions:
            function = getattr(optimized, name)

            stack.enter_context(
                patch.object(
                    optimized,
                    name,
                    instrument(name, function),
                )
            )

        for name in benchmark_functions:
            function = getattr(benchmark, name)

            stack.enter_context(
                patch.object(
                    benchmark,
                    name,
                    instrument(name, function),
                )
            )

        report = benchmark.run_benchmark(
            sample_percentage,
            user_buckets,
        )

    profile = {
        "sample_percentage": sample_percentage,
        "user_buckets": user_buckets,
        "sample_rows": report.get("sample_rows"),
        "benchmark_status": report["status"],
        "timings": {
            name: {
                "calls": record["calls"],
                "inclusive_seconds": round(record["inclusive_seconds"], 6),
                "exclusive_seconds": round(record["exclusive_seconds"], 6),
            }
            for name, record in timings.items()
        },
    }

    destination = directory / (
        f"profile_affinity_{sample_percentage}pct_u{user_buckets}.json"
    )

    destination.write_text(
        json.dumps(profile, indent=2),
        encoding="utf-8",
    )

    print("\nAFFINITY PIPELINE PROFILING")
    print("=" * 95)

    print(f"{'Function':43s}{'Calls':>8s}{'Inclusive (s)':>18s}{'Exclusive (s)':>18s}")

    print("-" * 95)

    for name, record in sorted(
        timings.items(),
        key=lambda item: item[1]["exclusive_seconds"],
        reverse=True,
    ):
        print(
            f"{name:43s}"
            f"{record['calls']:8d}"
            f"{record['inclusive_seconds']:18.4f}"
            f"{record['exclusive_seconds']:18.4f}"
        )

    print(f"\nProfile saved: {destination}")

    if report["status"] != "success":
        raise RuntimeError("Profiled benchmark failed.")

    return profile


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

    args = parser.parse_args()

    run_profile(
        args.sample_percentage,
        args.user_buckets,
    )


if __name__ == "__main__":
    main()
