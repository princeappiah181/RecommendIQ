"""Benchmark optimized historical feature materialization."""

import argparse
import json
import tempfile
import time
from datetime import UTC, datetime

from src.data.ingest import (
    create_connection,
    sql_literal,
)
from src.features.history import (
    HISTORICAL_FEATURES,
    INTERACTION_COLUMNS,
    build_training_history,
    load_feature_config,
)
from src.features.optimized_history import (
    materialize_training_history,
    register_materialized_history,
)
from src.features.resources import (
    configure_feature_connection,
    peak_memory_mib,
)
from src.utils.config import (
    load_config,
    resolve_path,
)
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)

KEYS = (
    "userId",
    "movieId",
    "timestamp",
)


def compare_features(
    connection,
    relative_tolerance,
    absolute_tolerance,
):
    """Compare every historical feature against its reference."""

    reference_count = connection.execute("""
        SELECT COUNT(*)
        FROM reference_history
    """).fetchone()[0]

    optimized_count = connection.execute("""
        SELECT COUNT(*)
        FROM optimized_history
    """).fetchone()[0]

    if reference_count != optimized_count:
        raise RuntimeError("Reference and optimized row counts differ.")

    for table in (
        "reference_history",
        "optimized_history",
    ):
        duplicates = connection.execute(f"""
            SELECT COUNT(*)
            FROM (
                SELECT userId, movieId, timestamp
                FROM {table}
                GROUP BY userId, movieId, timestamp
                HAVING COUNT(*) > 1
            )
        """).fetchone()[0]

        if duplicates:
            raise RuntimeError(f"{table}: duplicate interaction keys.")

    keys = ", ".join(KEYS)

    missing = connection.execute(f"""
        SELECT COUNT(*)
        FROM reference_history r
        ANTI JOIN optimized_history o
        USING ({keys})
    """).fetchone()[0]

    if missing:
        raise RuntimeError("Optimized interaction keys are missing.")

    original_columns = [column for column in INTERACTION_COLUMNS if column not in KEYS]

    original_conditions = " OR ".join(
        f"r.{column} IS DISTINCT FROM o.{column}" for column in original_columns
    )

    original_mismatches = connection.execute(f"""
        SELECT COUNT(*)

        FROM reference_history r

        INNER JOIN optimized_history o
            USING ({keys})

        WHERE {original_conditions}
    """).fetchone()[0]

    if original_mismatches:
        raise RuntimeError("Original interaction values changed.")

    expressions = []

    for feature in HISTORICAL_FEATURES:
        difference = f"ABS(r.{feature} - o.{feature})"

        tolerance = f"{absolute_tolerance} + {relative_tolerance} * ABS(r.{feature})"

        expressions.extend(
            [
                f"""
            COUNT(*) FILTER (
                WHERE r.{feature} IS NULL
                    OR o.{feature} IS NULL
                    OR NOT ISFINITE(
                        r.{feature}::DOUBLE
                    )
                    OR NOT ISFINITE(
                        o.{feature}::DOUBLE
                    )
                    OR {difference} > {tolerance}
            ) AS {feature}_mismatches
            """,
                f"""
            MAX({difference})
                AS {feature}_max_difference
            """,
            ]
        )

    query = ", ".join(expressions)

    values = connection.execute(f"""
        SELECT {query}

        FROM reference_history r

        INNER JOIN optimized_history o
            USING ({keys})
    """).fetchone()

    results = []

    for index, feature in enumerate(HISTORICAL_FEATURES):
        mismatches = values[2 * index]

        max_difference = values[2 * index + 1]

        results.append(
            {
                "feature": feature,
                "mismatches": mismatches,
                "max_absolute_difference": (max_difference),
                "passed": mismatches == 0,
            }
        )

    return {
        "reference_rows": reference_count,
        "optimized_rows": optimized_count,
        "original_value_mismatches": (original_mismatches),
        "missing_keys": missing,
        "features": results,
        "passed": all(result["passed"] for result in results),
    }


def run_benchmark(
    sample_percentage: int,
    user_buckets: int,
    movie_buckets: int,
):
    """Run a deterministic user-based benchmark."""

    if not 1 <= sample_percentage <= 10:
        raise ValueError("Benchmark sample must be between 1 and 10.")

    start = time.perf_counter()

    config = load_feature_config()

    history_config = config["history"]
    optimization = config["optimization"]

    optimization["batching"] = {
        "user_buckets": user_buckets,
        "movie_buckets": movie_buckets,
    }

    intermediate_directory = resolve_path(
        optimization["storage"]["intermediate_directory"]
    )

    intermediate_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_path = sql_literal(
        resolve_path("data/processed/splits/train.parquet").as_posix()
    )

    report = {
        "project": "RecommendIQ",
        "created_at": datetime.now(UTC).isoformat(),
        "sample_percentage": sample_percentage,
        "user_buckets": user_buckets,
        "movie_buckets": movie_buckets,
    }

    with tempfile.TemporaryDirectory(
        prefix="history_benchmark_",
        dir=intermediate_directory,
    ) as temporary:
        from pathlib import Path

        output_directory = Path(temporary)

        with create_connection(load_config()) as con:
            configure_feature_connection(
                con,
                optimization,
            )

            LOGGER.info("Materializing user-based sample.")

            con.execute(f"""
                CREATE TEMP TABLE train_split AS

                SELECT *

                FROM read_parquet({train_path})

                WHERE HASH(userId) % 100
                    < {sample_percentage}
            """)

            report["sample_rows"] = con.execute("""
                SELECT COUNT(*)
                FROM train_split
            """).fetchone()[0]

            report["sample_users"] = con.execute("""
                SELECT COUNT(DISTINCT userId)
                FROM train_split
            """).fetchone()[0]

            if report["sample_rows"] == 0:
                raise RuntimeError("Benchmark sample is empty.")

            LOGGER.info("Building reference history.")

            stage_start = time.perf_counter()

            build_training_history(
                con,
                history_config,
            )

            con.execute("""
                CREATE TEMP TABLE reference_history AS

                SELECT *
                FROM train_history_features
            """)

            report["reference_seconds"] = round(
                time.perf_counter() - stage_start,
                4,
            )

            report["reference_peak_memory_mib"] = peak_memory_mib()

            LOGGER.info("Building optimized history.")

            stage_start = time.perf_counter()

            records = materialize_training_history(
                con,
                history_config,
                optimization,
                output_directory,
            )

            register_materialized_history(
                con,
                history_config,
                output_directory,
            )

            con.execute("""
                CREATE TEMP TABLE optimized_history AS

                SELECT *
                FROM optimized_train_history_features
            """)

            report["optimized_seconds"] = round(
                time.perf_counter() - stage_start,
                4,
            )

            report["optimized_peak_memory_mib"] = peak_memory_mib()

            report["intermediate_files"] = len(records)

            report["intermediate_size_mib"] = round(
                sum(record["size_bytes"] for record in records) / 1024**2,
                4,
            )

            report["stage_summary"] = {}

            for stage in (
                "global",
                "user",
                "movie",
            ):
                stage_records = [
                    record for record in records if record["stage"] == stage
                ]

                report["stage_summary"][stage] = {
                    "rows": sum(record["rows"] for record in stage_records),
                    "seconds": round(
                        sum(record["total_seconds"] for record in stage_records),
                        4,
                    ),
                    "size_mib": round(
                        sum(record["size_bytes"] for record in stage_records) / 1024**2,
                        4,
                    ),
                }

            LOGGER.info("Comparing all historical features.")

            tolerances = optimization["equivalence"]

            report["equivalence"] = compare_features(
                con,
                float(tolerances["relative_tolerance"]),
                float(tolerances["absolute_tolerance"]),
            )

    report["speedup"] = round(
        report["reference_seconds"] / report["optimized_seconds"],
        4,
    )

    report["elapsed_seconds"] = round(
        time.perf_counter() - start,
        4,
    )

    report["peak_memory_mib"] = round(
        peak_memory_mib(),
        4,
    )

    report["status"] = "success" if report["equivalence"]["passed"] else "failed"

    destination = resolve_path(
        "reports/features/benchmarks/"
        f"history_{sample_percentage}pct_"
        f"u{user_buckets}_m{movie_buckets}.json"
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_report = destination.with_suffix(".tmp")

    try:
        temporary_report.write_text(
            json.dumps(
                report,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        temporary_report.replace(destination)

    finally:
        temporary_report.unlink(missing_ok=True)

    return report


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
        "--movie-buckets",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    report = run_benchmark(
        args.sample_percentage,
        args.user_buckets,
        args.movie_buckets,
    )

    print(
        json.dumps(
            report,
            indent=2,
        )
    )

    if report["status"] != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
