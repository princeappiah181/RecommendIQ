"""Summarize historical feature scalability benchmarks."""

import json

import pandas as pd

from src.utils.config import resolve_path


def main() -> None:
    """Collect and summarize historical benchmark results."""

    directory = resolve_path("reports/features/benchmarks")

    records = []

    for path in sorted(directory.glob("history_*.json")):
        with path.open(encoding="utf-8") as file:
            report = json.load(file)

        equivalence = report["equivalence"]

        mismatches = sum(feature["mismatches"] for feature in equivalence["features"])

        maximum_difference = max(
            feature["max_absolute_difference"] for feature in equivalence["features"]
        )

        records.append(
            {
                "sample_percentage": report["sample_percentage"],
                "sample_rows": report["sample_rows"],
                "sample_users": report["sample_users"],
                "user_buckets": report["user_buckets"],
                "movie_buckets": report["movie_buckets"],
                "reference_seconds": report["reference_seconds"],
                "optimized_seconds": report["optimized_seconds"],
                "speedup": report["speedup"],
                "runtime_reduction_pct": round(
                    100
                    * (1 - report["optimized_seconds"] / report["reference_seconds"]),
                    4,
                ),
                "optimized_rows_per_second": round(
                    report["sample_rows"] / report["optimized_seconds"],
                    2,
                ),
                "peak_memory_mib": report["peak_memory_mib"],
                "intermediate_files": report["intermediate_files"],
                "intermediate_size_mib": report["intermediate_size_mib"],
                "feature_mismatches": mismatches,
                "maximum_absolute_difference": maximum_difference,
                "equivalence_passed": equivalence["passed"],
                "total_seconds": report["elapsed_seconds"],
                "status": report["status"],
            }
        )

    if not records:
        raise RuntimeError("No historical benchmark reports found.")

    summary = pd.DataFrame(records).sort_values(
        [
            "sample_percentage",
            "user_buckets",
            "movie_buckets",
        ]
    )

    destination = directory / "history_scalability_summary.csv"

    summary.to_csv(
        destination,
        index=False,
    )

    print("\nHISTORICAL FEATURE SCALABILITY BENCHMARKS\n")

    print(summary.round(4).to_string(index=False))

    print(f"\nReport saved to: {destination}")

    if not summary["equivalence_passed"].all():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
