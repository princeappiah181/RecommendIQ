"""Scalable point-in-time personalized genre affinity computation."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import duckdb

from src.data.ingest import sql_literal
from src.features.affinity import (
    AFFINITY_FEATURES,
    build_affinity_features,
    validate_affinity_config,
)
from src.features.resources import ensure_disk_capacity, peak_memory_mib

GENRE_HISTORY_COLUMNS = (
    "userId",
    "movieId",
    "timestamp",
    "genre_id",
    "genre_rating_count",
    "genre_rating_sum",
    "genre_positive_count",
)


def validate_bucket(
    bucket: int,
    n_buckets: int,
) -> None:
    """Validate an entity-preserving bucket configuration."""

    if type(n_buckets) is not int or n_buckets <= 0:
        raise ValueError("Number of buckets must be a positive integer.")

    if type(bucket) is not int or not 0 <= bucket < n_buckets:
        raise ValueError("Invalid bucket index.")


def build_training_genre_history_batch(
    connection: duckdb.DuckDBPyConnection,
    config: dict[str, Any],
    bucket: int,
    n_buckets: int,
) -> None:
    """Materialize strictly historical genre statistics for one user bucket.

    All interactions belonging to the same user are assigned to
    the same bucket, preserving complete user-genre histories.

    Interactions occurring at the current timestamp are excluded
    from all historical statistics.
    """

    validate_affinity_config(config)

    validate_bucket(bucket, n_buckets)

    threshold = float(config["positive_rating_threshold"])

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE
            train_genre_history_batch AS

        WITH bucket_interactions AS (
            SELECT
                userId,
                movieId,
                timestamp,
                rating

            FROM train_split

            WHERE HASH(userId) % {n_buckets}
                = {bucket}
        ),

        expanded_interactions AS (
            SELECT
                r.userId,
                r.movieId,
                r.timestamp,
                r.rating,
                g.genre_id

            FROM bucket_interactions r

            INNER JOIN movie_genre_bridge g
                ON r.movieId = g.movieId
        )

        SELECT
            userId,
            movieId,
            timestamp,
            genre_id,

            COUNT(rating) OVER history_window
                AS genre_rating_count,

            SUM(rating) OVER history_window
                AS genre_rating_sum,

            SUM(
                CAST(
                    rating >= {threshold}
                    AS BIGINT
                )
            ) OVER history_window
                AS genre_positive_count

        FROM expanded_interactions

        WINDOW history_window AS (
            PARTITION BY userId, genre_id

            ORDER BY timestamp

            RANGE BETWEEN UNBOUNDED PRECEDING
                AND 1 PRECEDING
        )
    """)


def summarize_genre_history_batch(
    connection: duckdb.DuckDBPyConnection,
) -> dict[str, Any]:
    """Summarize the currently materialized genre history batch."""

    result = connection.execute("""
        SELECT
            COUNT(*) AS expanded_rows,

            COUNT(DISTINCT userId)
                AS unique_users,

            COUNT(DISTINCT movieId)
                AS unique_movies,

            COUNT(DISTINCT genre_id)
                AS unique_genres,

            COUNT(*) FILTER (
                WHERE genre_rating_count = 0
            ) AS zero_history_rows,

            COALESCE(
                MAX(genre_rating_count),
                0
            ) AS maximum_history_count

        FROM train_genre_history_batch
    """).fetchone()

    return {
        "expanded_rows": int(result[0]),
        "unique_users": int(result[1]),
        "unique_movies": int(result[2]),
        "unique_genres": int(result[3]),
        "zero_history_rows": int(result[4]),
        "maximum_history_count": int(result[5]),
    }


def build_training_content_batch(connection, bucket: int, n_buckets: int) -> None:
    """Materialize a bucket of previously computed full-context features."""
    validate_bucket(bucket, n_buckets)
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE train_content_batch AS
        SELECT * FROM train_content_features
        WHERE HASH(userId) % {n_buckets} = {bucket}
    """)


def write_partitioned_content(connection, directory, n_buckets, compression):
    """Partition completed training context by user hash."""

    validate_bucket(0, n_buckets)

    if compression not in {"zstd", "snappy", "uncompressed"}:
        raise ValueError("Unsupported compression format.")

    columns = connection.execute("DESCRIBE train_content_features").fetchall()

    names = [row[0] for row in columns]

    partition_column = "__affinity_bucket"

    if partition_column in names:
        raise ValueError("Partition column already exists.")

    projection = ", ".join('"' + name.replace('"', '""') + '"' for name in names)

    started = perf_counter()

    connection.execute(f"""
        COPY (
            SELECT *,
                CAST(
                    HASH(userId) % {n_buckets}
                    AS INTEGER
                ) AS {partition_column}
            FROM train_content_features
        )
        TO {sql_literal(str(directory))}
        (
            FORMAT PARQUET,
            PARTITION_BY ({partition_column}),
            COMPRESSION {compression}
        )
    """)

    elapsed = perf_counter() - started
    files = list(directory.rglob("*.parquet"))

    return projection, {
        "content_partition_seconds": round(elapsed, 4),
        "content_partition_files": len(files),
        "content_partition_size_mib": round(
            sum(file.stat().st_size for file in files) / 1024**2,
            4,
        ),
    }


def read_partitioned_content(connection, directory, bucket, n_buckets, projection):
    """Read only the requested physical user partition."""

    validate_bucket(bucket, n_buckets)

    files = sorted((directory / f"__affinity_bucket={bucket}").glob("*.parquet"))

    if files:
        connection.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE train_content_batch AS
            SELECT {projection}
            FROM read_parquet(?, hive_partitioning = false)
            """,
            [[str(file) for file in files]],
        )
    else:
        connection.execute("""
            CREATE OR REPLACE TEMP TABLE train_content_batch AS
            SELECT * FROM train_content_features
            WHERE FALSE
        """)


def _build_training_affinity_batch(
    connection,
    config,
    bucket,
    n_buckets,
    *,
    partition_directory=None,
    projection=None,
):
    """Assemble an affinity batch before integrity validation."""

    validate_affinity_config(config)
    validate_bucket(bucket, n_buckets)

    build_training_genre_history_batch(connection, config, bucket, n_buckets)

    if partition_directory is None:
        build_training_content_batch(connection, bucket, n_buckets)
    else:
        if projection is None:
            raise ValueError("Missing partition projection.")

        read_partitioned_content(
            connection,
            partition_directory,
            bucket,
            n_buckets,
            projection,
        )

    build_affinity_features(
        connection,
        partition="train",
        config=config,
        genre_history_relation="train_genre_history_batch",
        content_relation="train_content_batch",
        output_relation="train_affinity_batch_view",
    )

    connection.execute("""
        CREATE OR REPLACE TEMP TABLE train_affinity_batch AS
        SELECT * FROM train_affinity_batch_view
    """)


def build_training_affinity_batch(
    connection, config, bucket: int, n_buckets: int
) -> None:
    """Build and validate a standalone affinity batch."""

    _build_training_affinity_batch(connection, config, bucket, n_buckets)

    validate_affinity_batch(connection)


def validate_affinity_batch(connection) -> None:
    """Validate conservation, schema and numerical integrity."""
    expected = connection.execute(
        "SELECT COUNT(*) FROM train_content_batch"
    ).fetchone()[0]
    observed = connection.execute(
        "SELECT COUNT(*) FROM train_affinity_batch"
    ).fetchone()[0]
    if expected != observed:
        raise RuntimeError("Affinity batch record conservation failed.")
    duplicates = connection.execute("""
        SELECT COUNT(*) FROM (
            SELECT userId, movieId, timestamp FROM train_affinity_batch
            GROUP BY userId, movieId, timestamp HAVING COUNT(*) > 1
        )
    """).fetchone()[0]
    if duplicates:
        raise RuntimeError("Duplicate affinity batch interactions.")
    missing = connection.execute("""
        SELECT COUNT(*) FROM train_content_batch c
        ANTI JOIN train_affinity_batch a USING (userId, movieId, timestamp)
    """).fetchone()[0]
    if missing:
        raise RuntimeError("Missing affinity batch interactions.")
    content = connection.execute("DESCRIBE train_content_batch").fetchall()
    affinity = connection.execute("DESCRIBE train_affinity_batch").fetchall()
    if (
        tuple(c[0] for c in affinity)
        != tuple(c[0] for c in content) + AFFINITY_FEATURES
    ):
        raise RuntimeError("Unexpected affinity batch schema.")
    if [c[:2] for c in affinity[: len(content)]] != [c[:2] for c in content]:
        raise RuntimeError("Original column types changed.")
    changed = " OR ".join(f'c."{c[0]}" IS DISTINCT FROM a."{c[0]}"' for c in content)
    if connection.execute(f"""
        SELECT COUNT(*) FROM train_content_batch c
        JOIN train_affinity_batch a USING (userId, movieId, timestamp)
        WHERE {changed}
    """).fetchone()[0]:
        raise RuntimeError("Original content values changed.")
    invalid = " OR ".join(
        f"{f} IS NULL OR NOT ISFINITE(CAST({f} AS DOUBLE))" for f in AFFINITY_FEATURES
    )
    if connection.execute(
        f"SELECT COUNT(*) FROM train_affinity_batch WHERE {invalid}"
    ).fetchone()[0]:
        raise RuntimeError("Null or non-finite affinity features detected.")


def export_affinity_batch(
    connection, destination: Path, compression: str = "zstd"
) -> dict[str, Any]:
    """Atomically export a validated affinity batch to Parquet."""
    compression = compression.lower()
    if compression not in {"zstd", "snappy", "uncompressed"}:
        raise ValueError("Unsupported compression format.")
    destination = Path(destination)
    if destination.suffix != ".parquet":
        raise ValueError("Destination must be a Parquet file.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(".tmp.parquet")
    started = perf_counter()
    try:
        validate_affinity_batch(connection)
        expected = connection.execute(
            "SELECT COUNT(*) FROM train_affinity_batch"
        ).fetchone()[0]
        connection.execute(f"""
            COPY (SELECT * FROM train_affinity_batch)
            TO {sql_literal(str(temporary_path))}
            (FORMAT PARQUET, COMPRESSION {compression})
        """)
        observed = connection.execute(
            "SELECT COUNT(*) FROM read_parquet(?)", [str(temporary_path)]
        ).fetchone()[0]
        if observed != expected:
            raise RuntimeError("Exported affinity row count mismatch.")
        temporary_path.replace(destination)
        return {
            "file": str(destination),
            "row_count": int(observed),
            "size_bytes": destination.stat().st_size,
            "elapsed_seconds": round(perf_counter() - started, 4),
            "peak_memory_mib": round(peak_memory_mib(), 4),
        }
    finally:
        temporary_path.unlink(missing_ok=True)


def materialize_training_affinity(
    connection: duckdb.DuckDBPyConnection,
    config: dict[str, Any],
    optimization_config: dict[str, Any],
    output_directory: Path,
    *,
    partition_content: bool = False,
    single_validation: bool = False,
) -> dict[str, Any]:
    """Export affinity batches using configurable execution strategies."""

    validate_affinity_config(config)

    if type(partition_content) is not bool:
        raise TypeError("partition_content must be boolean.")

    if type(single_validation) is not bool:
        raise TypeError("single_validation must be boolean.")

    n_buckets = optimization_config["batching"]["affinity_user_buckets"]

    validate_bucket(0, n_buckets)

    compression = optimization_config["storage"]["compression"].lower()

    if compression not in {"zstd", "snappy", "uncompressed"}:
        raise ValueError("Unsupported compression format.")

    minimum = optimization_config["resources"]["minimum_free_disk_gib"]

    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)

    if any(directory.iterdir()):
        raise ValueError("Affinity output directory must be empty.")

    ensure_disk_capacity(directory, minimum)

    expected = connection.execute("SELECT COUNT(*) FROM train_split").fetchone()[0]

    content_count = connection.execute(
        "SELECT COUNT(*) FROM train_content_features"
    ).fetchone()[0]

    if expected == 0 or content_count != expected:
        raise RuntimeError("Invalid training or content row count.")

    started = perf_counter()
    records = []

    partition_details = {
        "content_partition_seconds": 0.0,
        "content_partition_files": 0,
        "content_partition_size_mib": 0.0,
    }

    with ExitStack() as stack:
        partition_directory = None
        projection = None

        if partition_content:
            temporary = stack.enter_context(
                TemporaryDirectory(
                    prefix="affinity_content_",
                    dir=directory.parent,
                )
            )

            partition_directory = Path(temporary) / "partitions"

            projection, partition_details = write_partitioned_content(
                connection,
                partition_directory,
                n_buckets,
                compression,
            )

        for bucket in range(n_buckets):
            ensure_disk_capacity(directory, minimum)
            batch_started = perf_counter()

            try:
                if not partition_content and not single_validation:
                    # Preserve the historical execution path.
                    build_training_affinity_batch(connection, config, bucket, n_buckets)
                else:
                    _build_training_affinity_batch(
                        connection,
                        config,
                        bucket,
                        n_buckets,
                        partition_directory=partition_directory,
                        projection=projection,
                    )

                    if not single_validation:
                        validate_affinity_batch(connection)

                # Export always performs full integrity validation.
                record = export_affinity_batch(
                    connection,
                    directory / f"bucket_{bucket:04d}.parquet",
                    compression,
                )

                record["bucket"] = bucket
                record["batch_seconds"] = round(perf_counter() - batch_started, 4)

                records.append(record)

            finally:
                connection.execute("DROP VIEW IF EXISTS train_affinity_batch_view")

                for table in (
                    "train_affinity_batch",
                    "train_content_batch",
                    "train_genre_history_batch",
                ):
                    connection.execute(f"DROP TABLE IF EXISTS {table}")

    observed = sum(record["row_count"] for record in records)

    if observed != expected:
        raise RuntimeError("Total affinity row count mismatch.")

    return {
        "row_count": observed,
        "user_buckets": n_buckets,
        "files": records,
        "size_bytes": sum(record["size_bytes"] for record in records),
        "elapsed_seconds": round(perf_counter() - started, 4),
        "peak_memory_mib": round(peak_memory_mib(), 4),
        "partition_content": partition_content,
        "single_validation": single_validation,
        **partition_details,
    }
