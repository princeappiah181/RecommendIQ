"""MovieLens CSV-to-Parquet ingestion pipeline."""

import argparse
import csv
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from src.data.schemas import TABLE_SCHEMAS
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def sql_literal(value: str | Path) -> str:
    """Safely represent a string as a SQL literal."""
    return "'" + str(value).replace("'", "''") + "'"


def calculate_sha256(path: Path) -> str:
    """Calculate a file checksum without loading it into memory."""
    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def create_connection(
    config: dict[str, Any],
) -> duckdb.DuckDBPyConnection:
    """Create a resource-controlled DuckDB connection."""
    connection = duckdb.connect(database=":memory:")

    processing = config["processing"]

    connection.execute(f"SET threads = {int(processing['threads'])}")

    connection.execute(f"SET memory_limit = {sql_literal(processing['memory_limit'])}")

    connection.execute("SET preserve_insertion_order = false")

    return connection


def validate_csv_header(
    source: Path,
    schema: dict[str, str],
) -> None:
    """Ensure the CSV header matches the expected schema."""
    with source.open("r", encoding="utf-8-sig", newline="") as file:
        header = next(csv.reader(file), [])

    expected = list(schema.keys())

    if header != expected:
        raise ValueError(
            f"Unexpected columns in {source.name}. "
            f"Expected {expected}, received {header}."
        )


def convert_table(
    connection: duckdb.DuckDBPyConnection,
    table_name: str,
    source: Path,
    destination: Path,
    compression: str = "zstd",
    expected_count: int | None = None,
) -> dict[str, Any]:
    """Convert one CSV table into a Parquet dataset."""

    if table_name not in TABLE_SCHEMAS:
        raise ValueError(f"Unknown table: {table_name}")

    if not source.is_file():
        raise FileNotFoundError(source)

    compression = compression.lower()

    if compression not in {"zstd", "snappy", "gzip", "uncompressed"}:
        raise ValueError(f"Unsupported compression: {compression}")

    schema = TABLE_SCHEMAS[table_name]
    validate_csv_header(source, schema)

    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary = destination.with_suffix(".tmp.parquet")

    schema_sql = ", ".join(
        f"{sql_literal(column)}: {sql_literal(dtype)}"
        for column, dtype in schema.items()
    )

    logger.info("Ingesting table: %s", table_name)

    start = time.perf_counter()

    query = f"""
        COPY (
            SELECT *
            FROM read_csv(
                {sql_literal(source)},
                header = true,
                auto_detect = false,
                delim = ',',
                quote = '"',
                escape = '"',
                columns = {{{schema_sql}}},
                ignore_errors = false
            )
        )
        TO {sql_literal(temporary)}
        (
            FORMAT PARQUET,
            COMPRESSION {compression}
        )
    """

    try:
        temporary.unlink(missing_ok=True)

        connection.execute(query)

        row_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM read_parquet(?)
            """,
            [str(temporary)],
        ).fetchone()[0]

        if expected_count is not None and row_count != expected_count:
            raise ValueError(
                f"{table_name}: expected "
                f"{expected_count:,} rows, "
                f"received {row_count:,}."
            )

        temporary.replace(destination)

    finally:
        temporary.unlink(missing_ok=True)

    source_bytes = source.stat().st_size
    destination_bytes = destination.stat().st_size

    result = {
        "table": table_name,
        "source_file": source.name,
        "output_file": destination.name,
        "row_count": row_count,
        "source_size_bytes": source_bytes,
        "output_size_bytes": destination_bytes,
        "compression_ratio": round(source_bytes / destination_bytes, 3),
        "source_sha256": calculate_sha256(source),
        "output_sha256": calculate_sha256(destination),
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    }

    logger.info(
        "%s completed | rows=%s | time=%.2fs",
        table_name,
        f"{row_count:,}",
        result["elapsed_seconds"],
    )

    return result


def run_ingestion(
    config: dict[str, Any],
) -> dict[str, Any]:
    """Run ingestion for all configured MovieLens tables."""

    raw_dir = resolve_path(config["paths"]["raw_dir"])
    processed_dir = resolve_path(config["paths"]["processed_dir"])
    report_dir = resolve_path(config["paths"]["report_dir"])

    processed_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = report_dir / "ingestion_manifest.json"
    manifest_path.unlink(missing_ok=True)

    expected_counts = config["validation"]["expected_counts"]

    manifest = {
        "project": config["project"]["name"],
        "dataset": config["dataset"]["name"],
        "created_at": datetime.now(UTC).isoformat(),
        "status": "success",
        "tables": [],
    }

    start = time.perf_counter()
    connection = create_connection(config)

    try:
        for table_name, filename in config["files"].items():
            result = convert_table(
                connection=connection,
                table_name=table_name,
                source=raw_dir / filename,
                destination=(processed_dir / f"{table_name}.parquet"),
                compression=config["processing"]["compression"],
                expected_count=expected_counts.get(table_name),
            )

            manifest["tables"].append(result)

    finally:
        connection.close()

    manifest["total_elapsed_seconds"] = round(time.perf_counter() - start, 3)

    temporary_manifest = manifest_path.with_suffix(".tmp")

    temporary_manifest.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    temporary_manifest.replace(manifest_path)

    logger.info("Ingestion completed successfully")
    logger.info("Manifest saved to %s", manifest_path)

    return manifest


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Ingest MovieLens datasets.")

    parser.add_argument(
        "--config",
        default="configs/data.yaml",
        help="Path to the YAML configuration file.",
    )

    args = parser.parse_args()

    config = load_config(args.config)
    run_ingestion(config)


if __name__ == "__main__":
    main()
