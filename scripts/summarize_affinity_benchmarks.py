"""Collect affinity benchmark reports into a reproducible CSV summary."""

import csv
import json
from pathlib import Path

from src.utils.config import resolve_path

COLUMNS = (
    "sample_percentage",
    "sample_rows",
    "sample_users",
    "user_buckets",
    "execution_order",
    "preparation_seconds",
    "reference_seconds",
    "optimized_seconds",
    "speedup",
    "runtime_reduction_pct",
    "optimized_rows_per_second",
    "peak_memory_mib",
    "reference_size_mib",
    "optimized_size_mib",
    "output_files",
    "feature_mismatches",
    "maximum_absolute_difference",
    "original_value_mismatches",
    "equivalence_passed",
    "comparison_seconds",
    "total_seconds",
    "status",
    "error",
)


def summarize(directory: Path):
    records = []

    for path in sorted(directory.glob("affinity_*pct_u*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        equivalence = report.get("equivalence", {})

        row = {column: report.get(column) for column in COLUMNS}

        for key in (
            "feature_mismatches",
            "maximum_absolute_difference",
        ):
            row[key] = equivalence.get(key)

        original = equivalence.get("original_value_mismatches")

        row["original_value_mismatches"] = (
            sum(original.values()) if isinstance(original, dict) else None
        )

        row["equivalence_passed"] = equivalence.get("passed")

        records.append(row)

    if not records:
        raise FileNotFoundError("No affinity benchmark JSON reports found.")

    records.sort(
        key=lambda row: (
            row["sample_percentage"],
            row["user_buckets"],
        )
    )

    output = directory / "affinity_scalability_summary.csv"
    temporary = output.with_suffix(".tmp")

    try:
        with temporary.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=COLUMNS,
            )
            writer.writeheader()
            writer.writerows(records)

        temporary.replace(output)

    finally:
        temporary.unlink(missing_ok=True)

    return output, records


def main():
    output, records = summarize(resolve_path("reports/features/benchmarks"))

    print(f"Summary saved: {output}")

    for row in records:
        print(
            f"{row['sample_percentage']}% | "
            f"{row['user_buckets']} buckets | "
            f"rows={row['sample_rows']} | "
            f"speedup={row['speedup']} | "
            f"equivalence={row['equivalence_passed']} | "
            f"{row['status']}"
        )

    if any(
        row["status"] != "success" or row["equivalence_passed"] is not True
        for row in records
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
