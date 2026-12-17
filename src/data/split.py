"""Leakage-aware chronological data splitting for RecommendIQ."""

import argparse
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml

from src.data.ingest import (
    calculate_sha256,
    create_connection,
    sql_literal,
)
from src.data.validate import register_tables, verify_manifest
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

PARTITIONS = ("train", "validation", "test")


def load_split_config(
    path: str | Path = "configs/split.yaml",
) -> dict[str, Any]:
    """Load and validate splitting configuration."""

    with resolve_path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise TypeError("Split configuration must be a mapping.")

    if "split" not in config:
        raise ValueError("Missing split configuration section.")

    config = config["split"]

    if config["strategy"] != "global_chronological":
        raise ValueError("Unsupported splitting strategy.")

    validate_ratios(config["ratios"])

    expected_columns = {
        "timestamp_column": "timestamp",
        "user_column": "userId",
        "item_column": "movieId",
        "rating_column": "rating",
    }

    for key, expected in expected_columns.items():
        if config[key] != expected:
            raise ValueError(f"Unsupported column: {key}")

    if not all(config["validation"].values()):
        raise ValueError("All integrity checks must be enabled.")

    if not all(config["cold_start"].values()):
        raise ValueError("Cold-start interactions must be retained.")

    threshold = float(config["positive_rating_threshold"])

    if not 0.5 <= threshold <= 5.0:
        raise ValueError("Invalid positive rating threshold.")

    return config


def validate_ratios(ratios: dict[str, float]) -> None:
    """Ensure split ratios are valid."""

    if set(ratios) != set(PARTITIONS):
        raise ValueError("Ratios must contain train, validation and test.")

    if any(not math.isfinite(value) or not 0 < value < 1 for value in ratios.values()):
        raise ValueError("All ratios must be between zero and one.")

    if not math.isclose(sum(ratios.values()), 1.0, abs_tol=1e-9):
        raise ValueError("Split ratios must sum to one.")


def determine_boundaries(
    connection: duckdb.DuckDBPyConnection,
    ratios: dict[str, float],
) -> dict[str, int]:
    """Determine global timestamp boundaries."""

    validate_ratios(ratios)

    train_quantile = float(ratios["train"])

    validation_quantile = float(ratios["train"] + ratios["validation"])

    row = connection.execute(
        """
        SELECT
            MIN(timestamp),
            QUANTILE_DISC(timestamp, ?),
            QUANTILE_DISC(timestamp, ?),
            MAX(timestamp)
        FROM ratings
        """,
        [train_quantile, validation_quantile],
    ).fetchone()

    if row is None or any(value is None for value in row):
        raise ValueError("Cannot split an empty dataset.")

    first, train_end, validation_end, last = map(int, row)

    if not first <= train_end < validation_end < last:
        raise ValueError("Timestamp boundaries cannot produce three partitions.")

    return {
        "first_timestamp": first,
        "train_end": train_end,
        "validation_end": validation_end,
        "last_timestamp": last,
    }


def timestamp_to_iso(timestamp: int) -> str:
    """Convert Unix timestamps to UTC ISO dates."""

    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat()


def build_split_views(
    connection: duckdb.DuckDBPyConnection,
    boundaries: dict[str, int],
    positive_threshold: float,
) -> None:
    """Create chronological partition views."""

    train_end = int(boundaries["train_end"])
    validation_end = int(boundaries["validation_end"])
    threshold = float(positive_threshold)

    if not 0.5 <= threshold <= 5.0:
        raise ValueError("Invalid positive rating threshold.")

    conditions = {
        "train": f"timestamp <= {train_end}",
        "validation": (f"timestamp > {train_end} AND timestamp <= {validation_end}"),
        "test": f"timestamp > {validation_end}",
    }

    for partition, condition in conditions.items():
        connection.execute(f"""
            CREATE OR REPLACE TEMP VIEW {partition}_split AS
            SELECT
                userId,
                movieId,
                rating,
                timestamp,
                CAST(rating >= {threshold} AS UTINYINT)
                    AS liked,
                CAST(
                    CASE
                        WHEN rating >= 4.5 THEN 3
                        WHEN rating >= {threshold} THEN 2
                        WHEN rating >= 3.0 THEN 1
                        ELSE 0
                    END AS UTINYINT
                ) AS relevance
            FROM ratings
            WHERE {condition}
        """)


def export_partitions(
    connection: duckdb.DuckDBPyConnection,
    output_dir: Path,
    compression: str = "zstd",
) -> dict[str, Any]:
    """Export partition views to compressed Parquet files."""

    if compression not in {"zstd", "snappy", "gzip"}:
        raise ValueError("Unsupported Parquet compression.")

    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = {}

    for partition in PARTITIONS:
        destination = output_dir / f"{partition}.parquet"

        temporary = output_dir / f"{partition}.tmp.parquet"

        temporary.unlink(missing_ok=True)

        try:
            connection.execute(f"""
                COPY (
                    SELECT *
                    FROM {partition}_split
                )
                TO {sql_literal(str(temporary))}
                (
                    FORMAT PARQUET,
                    COMPRESSION {compression}
                )
            """)

            row_count = connection.execute(
                "SELECT COUNT(*) FROM read_parquet(?)",
                [str(temporary)],
            ).fetchone()[0]

            if row_count == 0:
                raise ValueError(f"Empty partition: {partition}")

            temporary.replace(destination)

        finally:
            temporary.unlink(missing_ok=True)

        outputs[partition] = {
            "filename": destination.name,
            "row_count": int(row_count),
            "size_bytes": destination.stat().st_size,
            "sha256": calculate_sha256(destination),
        }

        logger.info(
            "Exported %s | rows=%s",
            partition,
            f"{row_count:,}",
        )

    return outputs


def register_split_files(
    connection: duckdb.DuckDBPyConnection,
    output_dir: Path,
) -> None:
    """Register exported files for independent validation."""

    for partition in PARTITIONS:
        path = output_dir / f"{partition}.parquet"

        connection.execute(f"""
            CREATE OR REPLACE TEMP VIEW {partition}_split AS
            SELECT *
            FROM read_parquet({sql_literal(str(path))})
        """)


def summarize_partitions(
    connection: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:
    """Generate partition-level summary statistics."""

    frames = []

    for partition in PARTITIONS:
        frame = connection.execute(f"""
            SELECT
                '{partition}' AS partition,
                COUNT(*) AS n_ratings,
                COUNT(DISTINCT userId) AS n_users,
                COUNT(DISTINCT movieId) AS n_movies,
                MIN(timestamp) AS min_timestamp,
                MAX(timestamp) AS max_timestamp,
                AVG(rating) AS mean_rating,
                SUM(liked) AS n_positive,
                COUNT(*) - SUM(liked) AS n_negative,
                100.0 * AVG(liked) AS positive_percent
            FROM {partition}_split
        """).df()

        frames.append(frame)

    summary = pd.concat(frames, ignore_index=True)

    summary["percentage"] = 100 * summary["n_ratings"] / summary["n_ratings"].sum()

    summary["first_date"] = pd.to_datetime(
        summary["min_timestamp"],
        unit="s",
        utc=True,
    )

    summary["last_date"] = pd.to_datetime(
        summary["max_timestamp"],
        unit="s",
        utc=True,
    )

    return summary


def build_training_entities(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    """Create lookup tables using training interactions only."""

    connection.execute("""
        CREATE OR REPLACE TEMP TABLE training_users AS
        SELECT DISTINCT userId
        FROM train_split
    """)

    connection.execute("""
        CREATE OR REPLACE TEMP TABLE training_movies AS
        SELECT DISTINCT movieId
        FROM train_split
    """)


def summarize_cold_start(
    connection: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:
    """Identify cold-start evaluation interactions."""

    build_training_entities(connection)

    frames = []

    for partition in ("validation", "test"):
        frame = connection.execute(f"""
            WITH classified AS (
                SELECT
                    e.userId,
                    e.movieId,
                    e.liked,
                    CASE
                        WHEN u.userId IS NOT NULL
                            AND m.movieId IS NOT NULL
                            THEN 'warm_start'
                        WHEN u.userId IS NULL
                            AND m.movieId IS NOT NULL
                            THEN 'cold_user'
                        WHEN u.userId IS NOT NULL
                            AND m.movieId IS NULL
                            THEN 'cold_movie'
                        ELSE 'double_cold_start'
                    END AS category
                FROM {partition}_split e
                LEFT JOIN training_users u
                    ON e.userId = u.userId
                LEFT JOIN training_movies m
                    ON e.movieId = m.movieId
            )
            SELECT
                '{partition}' AS partition,
                category,
                COUNT(*) AS n_interactions,
                COUNT(DISTINCT userId) AS n_users,
                COUNT(DISTINCT movieId) AS n_movies,
                SUM(liked) AS n_positive,
                100.0 * COUNT(*) /
                    SUM(COUNT(*)) OVER () AS percentage
            FROM classified
            GROUP BY category
            ORDER BY category
        """).df()

        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def summarize_targets(
    connection: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:
    """Summarize regression, classification and ranking targets."""

    frames = []

    for partition in PARTITIONS:
        frame = connection.execute(f"""
            SELECT
                '{partition}' AS partition,
                rating,
                liked,
                relevance,
                COUNT(*) AS n_interactions,
                100.0 * COUNT(*) /
                    SUM(COUNT(*)) OVER () AS percentage
            FROM {partition}_split
            GROUP BY rating, liked, relevance
            ORDER BY rating
        """).df()

        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def validate_splits(
    connection: duckdb.DuckDBPyConnection,
    summary: pd.DataFrame,
    positive_threshold: float = 4.0,
) -> dict[str, Any]:
    """Validate chronological order and record integrity."""

    indexed = summary.set_index("partition")

    source_count = connection.execute("SELECT COUNT(*) FROM ratings").fetchone()[0]

    output_count = int(summary["n_ratings"].sum())

    train_end = indexed.loc["train", "max_timestamp"]
    validation_start = indexed.loc["validation", "min_timestamp"]

    validation_end = indexed.loc["validation", "max_timestamp"]

    test_start = indexed.loc["test", "min_timestamp"]

    checks = {
        "record_conservation": output_count == source_count,
        "nonempty_partitions": bool((summary["n_ratings"] > 0).all()),
        "train_before_validation": bool(train_end < validation_start),
        "validation_before_test": bool(validation_end < test_start),
    }

    connection.execute("""
        CREATE OR REPLACE TEMP VIEW all_split_ratings AS
        SELECT * FROM train_split
        UNION ALL
        SELECT * FROM validation_split
        UNION ALL
        SELECT * FROM test_split
    """)

    duplicates = connection.execute("""
        SELECT COALESCE(SUM(n - 1), 0)
        FROM (
            SELECT
                userId,
                movieId,
                COUNT(*) AS n
            FROM all_split_ratings
            GROUP BY userId, movieId
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    checks["unique_interactions"] = duplicates == 0

    missing_records = connection.execute("""
        SELECT COUNT(*)
        FROM ratings r
        ANTI JOIN all_split_ratings s
            ON r.userId = s.userId
            AND r.movieId = s.movieId
            AND r.rating = s.rating
            AND r.timestamp = s.timestamp
    """).fetchone()[0]

    checks["complete_source_coverage"] = missing_records == 0

    threshold = float(positive_threshold)

    invalid_targets = connection.execute(
        """
        SELECT COUNT(*)
        FROM all_split_ratings
        WHERE liked IS NULL
            OR relevance IS NULL
            OR liked != CAST(rating >= ? AS UTINYINT)
            OR relevance != CASE
                WHEN rating >= 4.5 THEN 3
                WHEN rating >= ? THEN 2
                WHEN rating >= 3.0 THEN 1
                ELSE 0
            END
        """,
        [threshold, threshold],
    ).fetchone()[0]

    checks["valid_targets"] = invalid_targets == 0

    checks = {name: bool(passed) for name, passed in checks.items()}

    return {
        "status": ("passed" if all(checks.values()) else "failed"),
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "failed_checks": sum(not passed for passed in checks.values()),
        "source_records": int(source_count),
        "output_records": output_count,
        "duplicate_interactions": int(duplicates),
        "missing_records": int(missing_records),
        "invalid_targets": int(invalid_targets),
        "checks": checks,
    }


def write_json(
    path: Path,
    content: dict[str, Any],
) -> None:
    """Write JSON reports atomically."""

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(content, indent=2),
        encoding="utf-8",
    )

    temporary.replace(path)


def run_splitting(
    data_config: dict[str, Any],
    split_config: dict[str, Any],
) -> dict[str, Any]:
    """Execute the complete chronological splitting pipeline."""

    start = time.perf_counter()

    processed_dir = resolve_path(data_config["paths"]["processed_dir"])

    data_report_dir = resolve_path(data_config["paths"]["report_dir"])

    output_dir = resolve_path(split_config["output"]["directory"])

    report_dir = resolve_path(split_config["output"]["report_directory"])

    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = report_dir / "split_manifest.json"
    manifest_path.unlink(missing_ok=True)

    validation = json.loads(
        (data_report_dir / "validation_report.json").read_text(encoding="utf-8")
    )

    if validation["summary"]["status"] != "passed":
        raise ValueError("Source dataset failed validation.")

    integrity = verify_manifest(processed_dir, data_report_dir)

    if not all(check["passed"] for check in integrity):
        raise ValueError("Source dataset integrity check failed.")

    threshold = float(split_config["positive_rating_threshold"])

    if threshold != float(data_config["targets"]["positive_rating_threshold"]):
        raise ValueError("Inconsistent positive rating threshold.")

    logger.info("Starting chronological splitting")

    with create_connection(data_config) as connection:
        register_tables(connection, processed_dir)

        boundaries = determine_boundaries(
            connection,
            split_config["ratios"],
        )

        logger.info(
            "Training boundary: %s",
            timestamp_to_iso(boundaries["train_end"]),
        )

        logger.info(
            "Validation boundary: %s",
            timestamp_to_iso(boundaries["validation_end"]),
        )

        build_split_views(
            connection,
            boundaries,
            threshold,
        )

        outputs = export_partitions(
            connection,
            output_dir,
            split_config["output"]["compression"],
        )

        register_split_files(connection, output_dir)

        summary = summarize_partitions(connection)

        leakage = validate_splits(
            connection,
            summary,
            threshold,
        )

        write_json(
            report_dir / "leakage_report.json",
            leakage,
        )

        if leakage["status"] != "passed":
            raise ValueError("Split integrity validation failed.")

        cold_start = summarize_cold_start(connection)

        targets = summarize_targets(connection)

    summary.to_csv(
        report_dir / "split_summary.csv",
        index=False,
    )

    cold_start.to_csv(
        report_dir / "cold_start_summary.csv",
        index=False,
    )

    targets.to_csv(
        report_dir / "target_distribution.csv",
        index=False,
    )

    temporal_report = {
        "timestamps": boundaries,
        "utc_dates": {
            key: timestamp_to_iso(value) for key, value in boundaries.items()
        },
        "boundary_policy": {
            "train": "timestamp <= train_end",
            "validation": ("train_end < timestamp <= validation_end"),
            "test": "timestamp > validation_end",
        },
    }

    write_json(
        report_dir / "temporal_boundaries.json",
        temporal_report,
    )

    manifest = {
        "project": data_config["project"]["name"],
        "dataset": data_config["dataset"]["name"],
        "created_at": datetime.now(UTC).isoformat(),
        "status": "success",
        "strategy": split_config["strategy"],
        "requested_ratios": split_config["ratios"],
        "positive_rating_threshold": threshold,
        "relevance_definition": {
            "3": "rating >= 4.5",
            "2": f"rating >= {threshold} and below 4.5",
            "1": f"rating >= 3.0 and below {threshold}",
            "0": "otherwise",
        },
        "cold_start_reference": "training_only",
        "source_sha256": calculate_sha256(processed_dir / "ratings.parquet"),
        "boundaries": temporal_report,
        "partitions": outputs,
        "integrity_validation": leakage["status"],
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    }

    write_json(manifest_path, manifest)

    logger.info(
        "Splitting completed in %.2f seconds",
        manifest["elapsed_seconds"],
    )

    return manifest


def main() -> None:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(
        description="Create chronological MovieLens partitions."
    )

    parser.add_argument(
        "--data-config",
        default="configs/data.yaml",
    )

    parser.add_argument(
        "--split-config",
        default="configs/split.yaml",
    )

    args = parser.parse_args()

    run_splitting(
        load_config(args.data_config),
        load_split_config(args.split_config),
    )


if __name__ == "__main__":
    main()
