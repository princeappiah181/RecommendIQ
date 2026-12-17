"""Data quality and integrity validation for MovieLens."""

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from src.data.ingest import (
    calculate_sha256,
    create_connection,
    sql_literal,
)
from src.data.schemas import TABLE_SCHEMAS
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def make_check(
    name: str,
    observed: int,
    expected: int = 0,
    severity: str = "error",
) -> dict[str, Any]:
    """Create a standardized validation result."""

    return {
        "check": name,
        "observed": observed,
        "expected": expected,
        "severity": severity,
        "passed": observed == expected,
    }


def verify_manifest(
    processed_dir: Path,
    report_dir: Path,
) -> list[dict[str, Any]]:
    """Verify processed files against the ingestion manifest."""

    manifest_path = report_dir / "ingestion_manifest.json"

    if not manifest_path.is_file():
        raise FileNotFoundError("Successful ingestion manifest not found.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("status") != "success":
        raise ValueError("Ingestion was not successful.")

    checks = []

    entries = {entry["table"]: entry for entry in manifest["tables"]}

    for table in TABLE_SCHEMAS:
        path = processed_dir / f"{table}.parquet"
        entry = entries.get(table)

        valid = (
            entry is not None
            and path.is_file()
            and calculate_sha256(path) == entry["output_sha256"]
        )

        checks.append(
            make_check(
                f"{table}.checksum",
                observed=int(not valid),
            )
        )

    return checks


def register_tables(
    connection: duckdb.DuckDBPyConnection,
    processed_dir: Path,
) -> None:
    """Register Parquet files as DuckDB views."""

    for table in TABLE_SCHEMAS:
        path = processed_dir / f"{table}.parquet"

        if not path.is_file():
            raise FileNotFoundError(path)

        connection.execute(
            f"""
            CREATE OR REPLACE VIEW {table} AS
            SELECT *
            FROM read_parquet({sql_literal(path)})
            """
        )


def validate_schema(
    connection: duckdb.DuckDBPyConnection,
    table: str,
) -> dict[str, Any]:
    """Validate column names and data types."""

    if table not in TABLE_SCHEMAS:
        raise ValueError(f"Unknown table: {table}")

    rows = connection.execute(f"DESCRIBE {table}").fetchall()

    actual_schema = {row[0]: row[1] for row in rows}

    expected_schema = TABLE_SCHEMAS[table]

    valid = list(actual_schema.items()) == list(expected_schema.items())

    result = make_check(
        f"{table}.schema",
        observed=int(not valid),
    )

    result["actual_schema"] = actual_schema
    result["expected_schema"] = expected_schema

    return result


def validate_table(
    connection: duckdb.DuckDBPyConnection,
    table: str,
    expected_count: int,
) -> list[dict[str, Any]]:
    """Validate row counts and missing values."""

    if table not in TABLE_SCHEMAS:
        raise ValueError(f"Unknown table: {table}")

    columns = TABLE_SCHEMAS[table]

    expressions = ", ".join(
        f'COUNT(*) FILTER (WHERE "{column}" IS NULL)' for column in columns
    )

    row = connection.execute(
        f"""
        SELECT COUNT(*), {expressions}
        FROM {table}
        """
    ).fetchone()

    checks = [
        make_check(
            f"{table}.row_count",
            observed=row[0],
            expected=expected_count,
        )
    ]

    for column, count in zip(columns, row[1:], strict=True):
        severity = "error"

        # External movie identifiers and tag text
        # may be unavailable.
        if (table, column) in {
            ("links", "imdbId"),
            ("links", "tmdbId"),
            ("tags", "tag"),
        }:
            severity = "warning"

        checks.append(
            make_check(
                f"{table}.{column}.nulls",
                observed=count,
                severity=severity,
            )
        )

    return checks


def count_query(
    connection: duckdb.DuckDBPyConnection,
    name: str,
    query: str,
    expected: int = 0,
    severity: str = "error",
) -> dict[str, Any]:
    """Execute a scalar SQL validation query."""

    observed = connection.execute(query).fetchone()[0]

    return make_check(
        name=name,
        observed=int(observed),
        expected=expected,
        severity=severity,
    )


def validate_ratings(
    connection: duckdb.DuckDBPyConnection,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Validate rating values and user interactions."""

    validation = config["validation"]

    allowed = ", ".join(str(float(value)) for value in validation["allowed_ratings"])

    queries = {
        "ratings.invalid_values": f"""
            SELECT COUNT(*)
            FROM ratings
            WHERE rating IS NULL
               OR rating NOT IN ({allowed})
        """,
        "ratings.invalid_identifiers": """
            SELECT COUNT(*)
            FROM ratings
            WHERE userId <= 0 OR movieId <= 0
        """,
        "ratings.invalid_timestamps": """
            SELECT COUNT(*)
            FROM ratings
            WHERE timestamp <= 0
               OR timestamp > epoch(current_timestamp)
        """,
        "ratings.duplicate_interactions": """
            SELECT COALESCE(SUM(n - 1), 0)
            FROM (
                SELECT userId, movieId, COUNT(*) AS n
                FROM ratings
                GROUP BY userId, movieId
                HAVING COUNT(*) > 1
            )
        """,
    }

    checks = [count_query(connection, name, query) for name, query in queries.items()]

    checks.append(
        count_query(
            connection,
            "ratings.unique_users",
            "SELECT COUNT(DISTINCT userId) FROM ratings",
            expected=validation["expected_unique_users"],
        )
    )

    return checks


def validate_relationships(
    connection: duckdb.DuckDBPyConnection,
) -> list[dict[str, Any]]:
    """Validate primary keys and movie references."""

    queries = {
        "movies.duplicate_ids": """
            SELECT COUNT(*) - COUNT(DISTINCT movieId)
            FROM movies
        """,
        "links.duplicate_ids": """
            SELECT COUNT(*) - COUNT(DISTINCT movieId)
            FROM links
        """,
        "movies.invalid_identifiers": """
            SELECT COUNT(*)
            FROM movies
            WHERE movieId <= 0
        """,
        "links.invalid_identifiers": """
            SELECT COUNT(*)
            FROM links
            WHERE movieId <= 0
        """,
        "ratings.orphan_movies": """
            SELECT COUNT(*)
            FROM ratings r
            ANTI JOIN movies m
            ON r.movieId = m.movieId
        """,
        "tags.orphan_movies": """
            SELECT COUNT(*)
            FROM tags t
            ANTI JOIN movies m
            ON t.movieId = m.movieId
        """,
        "links.orphan_movies": """
            SELECT COUNT(*)
            FROM links l
            ANTI JOIN movies m
            ON l.movieId = m.movieId
        """,
        "movies.missing_links": """
            SELECT COUNT(*)
            FROM movies m
            ANTI JOIN links l
            ON m.movieId = l.movieId
        """,
        "tags.invalid_identifiers": """
            SELECT COUNT(*)
            FROM tags
            WHERE userId <= 0 OR movieId <= 0
        """,
        "tags.invalid_timestamps": """
            SELECT COUNT(*)
            FROM tags
            WHERE timestamp <= 0
               OR timestamp > epoch(current_timestamp)
        """,
    }

    checks = [count_query(connection, name, query) for name, query in queries.items()]

    checks.append(
        count_query(
            connection,
            "tags.duplicate_records",
            """
            SELECT COALESCE(SUM(n - 1), 0)
            FROM (
                SELECT
                    userId,
                    movieId,
                    tag,
                    timestamp,
                    COUNT(*) AS n
                FROM tags
                GROUP BY
                    userId, movieId, tag, timestamp
                HAVING COUNT(*) > 1
            )
            """,
            severity="warning",
        )
    )

    return checks


def summarize_checks(
    checks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize validation results."""

    errors = sum(
        not check["passed"] and check["severity"] == "error" for check in checks
    )

    warnings = sum(
        not check["passed"] and check["severity"] == "warning" for check in checks
    )

    return {
        "total_checks": len(checks),
        "passed_checks": sum(check["passed"] for check in checks),
        "failed_checks": errors + warnings,
        "critical_errors": errors,
        "warnings": warnings,
        "status": "failed" if errors else "passed",
    }


def run_validation(
    config: dict[str, Any],
) -> dict[str, Any]:
    """Execute the complete validation pipeline."""

    start = time.perf_counter()

    processed_dir = resolve_path(config["paths"]["processed_dir"])

    report_dir = resolve_path(config["paths"]["report_dir"])

    report_dir.mkdir(parents=True, exist_ok=True)

    report_path = report_dir / "validation_report.json"
    report_path.unlink(missing_ok=True)

    logger.info("Starting dataset validation")

    checks = verify_manifest(processed_dir, report_dir)

    # Do not query corrupted or missing files.
    if all(check["passed"] for check in checks):
        with create_connection(config) as connection:
            register_tables(connection, processed_dir)

            for table in TABLE_SCHEMAS:
                checks.append(validate_schema(connection, table))

            # Stop semantic checks if a schema is invalid.
            if all(check["passed"] for check in checks):
                for table in TABLE_SCHEMAS:
                    logger.info("Validating %s", table)

                    checks.extend(
                        validate_table(
                            connection,
                            table,
                            config["validation"]["expected_counts"][table],
                        )
                    )

                logger.info("Validating rating interactions")

                checks.extend(validate_ratings(connection, config))

                logger.info("Validating relationships")

                checks.extend(validate_relationships(connection))

    summary = summarize_checks(checks)

    report = {
        "project": config["project"]["name"],
        "dataset": config["dataset"]["name"],
        "created_at": datetime.now(UTC).isoformat(),
        "summary": summary,
        "checks": checks,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    }

    temporary = report_path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    temporary.replace(report_path)

    for check in checks:
        if not check["passed"]:
            log = logger.error if check["severity"] == "error" else logger.warning

            log(
                "%s | observed=%s | expected=%s",
                check["check"],
                check["observed"],
                check["expected"],
            )

    logger.info(
        "Validation complete | checks=%s | passed=%s | errors=%s | warnings=%s",
        summary["total_checks"],
        summary["passed_checks"],
        summary["critical_errors"],
        summary["warnings"],
    )

    logger.info("Report saved to %s", report_path)

    return report


def main() -> None:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(description="Validate MovieLens datasets.")

    parser.add_argument(
        "--config",
        default="configs/data.yaml",
    )

    args = parser.parse_args()

    report = run_validation(load_config(args.config))

    if report["summary"]["critical_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
