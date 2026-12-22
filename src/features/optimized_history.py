"""Resource-aware point-in-time historical feature computation."""

import time
from pathlib import Path
from typing import Any

import duckdb

from src.data.ingest import sql_literal
from src.features.history import build_feature_projection
from src.features.resources import (
    ensure_disk_capacity,
    peak_memory_mib,
)
from src.features.statistics import rating_std_expression


def build_global_timestamp_history(
    connection: duckdb.DuckDBPyConnection,
    history_config: dict[str, Any],
) -> None:
    """Materialize strictly historical global timestamp statistics."""

    threshold = float(history_config["positive_rating_threshold"])

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE
            global_timestamp_history AS

        WITH timestamp_statistics AS (
            SELECT
                timestamp,

                COUNT(*) AS rating_count,

                SUM(rating::DOUBLE)
                    AS rating_sum,

                SUM(
                    CAST(
                        rating >= {threshold}
                        AS BIGINT
                    )
                ) AS positive_count

            FROM train_split

            GROUP BY timestamp
        ),

        cumulative_statistics AS (
            SELECT
                timestamp,

                SUM(rating_count) OVER history_window
                    AS historical_count,

                SUM(rating_sum) OVER history_window
                    AS historical_sum,

                SUM(positive_count) OVER history_window
                    AS historical_positive_count

            FROM timestamp_statistics

            WINDOW history_window AS (
                ORDER BY timestamp

                ROWS BETWEEN UNBOUNDED PRECEDING
                    AND 1 PRECEDING
            )
        )

        SELECT
            timestamp,

            CAST(
                COALESCE(historical_count, 0)
                AS BIGINT
            ) AS global_rating_count,

            historical_sum
                / NULLIF(historical_count, 0)
                AS global_mean_rating,

            historical_positive_count
                / NULLIF(historical_count, 0)
                AS global_positive_ratio

        FROM cumulative_statistics
    """)


def build_entity_history(
    connection: duckdb.DuckDBPyConnection,
    entity: str,
    history_config: dict[str, Any],
    bucket: int,
    n_buckets: int,
) -> None:
    """Materialize historical statistics for complete entity histories."""

    entities = {
        "user": "userId",
        "movie": "movieId",
    }

    if entity not in entities:
        raise ValueError("Invalid historical entity.")

    if n_buckets <= 0 or not 0 <= bucket < n_buckets:
        raise ValueError("Invalid bucket configuration.")

    entity_column = entities[entity]

    threshold = float(history_config["positive_rating_threshold"])

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE
            {entity}_history_batch AS

        SELECT
            userId,
            movieId,
            timestamp,

            COUNT(rating) OVER history_window
                AS {entity}_rating_count,

            AVG(rating) OVER history_window
                AS {entity}_mean_rating,

            
            {rating_std_expression("history_window")}
                AS {entity}_rating_std,

            MIN(rating) OVER history_window
                AS {entity}_min_rating,

            MAX(rating) OVER history_window
                AS {entity}_max_rating,

            AVG(
                CAST(
                    rating >= {threshold}
                    AS DOUBLE
                )
            ) OVER history_window
                AS {entity}_positive_ratio,

            MIN(timestamp) OVER history_window
                AS {entity}_first_timestamp,

            MAX(timestamp) OVER history_window
                AS {entity}_last_timestamp

        FROM train_split

        WHERE HASH({entity_column}) % {n_buckets}
            = {bucket}

        WINDOW history_window AS (
            PARTITION BY {entity_column}

            ORDER BY timestamp

            RANGE BETWEEN UNBOUNDED PRECEDING
                AND 1 PRECEDING
        )
    """)


def export_history_table(
    connection: duckdb.DuckDBPyConnection,
    table: str,
    destination: Path,
    compression: str = "zstd",
) -> dict[str, Any]:
    """Export a historical intermediate table atomically."""

    allowed_tables = {
        "global_timestamp_history",
        "user_history_batch",
        "movie_history_batch",
    }

    if table not in allowed_tables:
        raise ValueError("Invalid historical table.")

    if compression not in {
        "zstd",
        "snappy",
        "uncompressed",
    }:
        raise ValueError("Unsupported compression.")

    start = time.perf_counter()

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = destination.with_suffix(".tmp.parquet")

    temporary.unlink(missing_ok=True)

    try:
        connection.execute(f"""
            COPY (
                SELECT *
                FROM {table}
            )

            TO {sql_literal(temporary.as_posix())}

            (
                FORMAT PARQUET,
                COMPRESSION {compression}
            )
        """)

        expected = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

        observed = connection.execute(
            """
            SELECT COUNT(*)
            FROM read_parquet(?)
            """,
            [str(temporary)],
        ).fetchone()[0]

        if observed != expected:
            raise RuntimeError("Historical export row count mismatch.")

        temporary.replace(destination)

    finally:
        temporary.unlink(missing_ok=True)

    return {
        "table": table,
        "file": str(destination),
        "rows": observed,
        "size_bytes": destination.stat().st_size,
        "elapsed_seconds": round(
            time.perf_counter() - start,
            4,
        ),
        "peak_memory_mib": round(
            peak_memory_mib(),
            4,
        ),
    }


def materialize_training_history(
    connection: duckdb.DuckDBPyConnection,
    history_config: dict[str, Any],
    optimization_config: dict[str, Any],
    output_directory: Path,
) -> list[dict[str, Any]]:
    """Materialize reusable historical statistics."""

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    compression = optimization_config["storage"]["compression"]

    reserve = float(optimization_config["resources"]["minimum_free_disk_gib"])

    records = []

    ensure_disk_capacity(
        output_directory,
        reserve,
    )

    start = time.perf_counter()

    build_global_timestamp_history(
        connection,
        history_config,
    )

    record = export_history_table(
        connection,
        "global_timestamp_history",
        output_directory / "global.parquet",
        compression,
    )

    record["stage"] = "global"
    record["bucket"] = None

    record["total_seconds"] = round(
        time.perf_counter() - start,
        4,
    )

    records.append(record)

    connection.execute("""
        DROP TABLE global_timestamp_history
    """)

    for entity in ("user", "movie"):
        n_buckets = int(optimization_config["batching"][f"{entity}_buckets"])

        if n_buckets < 1:
            raise ValueError("Bucket count must be positive.")

        for bucket in range(n_buckets):
            ensure_disk_capacity(
                output_directory,
                reserve,
            )

            start = time.perf_counter()

            build_entity_history(
                connection,
                entity,
                history_config,
                bucket,
                n_buckets,
            )

            destination = output_directory / entity / f"bucket_{bucket:04d}.parquet"

            record = export_history_table(
                connection,
                f"{entity}_history_batch",
                destination,
                compression,
            )

            record["stage"] = entity
            record["bucket"] = bucket

            record["total_seconds"] = round(
                time.perf_counter() - start,
                4,
            )

            records.append(record)

            connection.execute(f"DROP TABLE {entity}_history_batch")

    expected = connection.execute("""
        SELECT COUNT(*)
        FROM train_split
    """).fetchone()[0]

    for entity in ("user", "movie"):
        observed = sum(
            record["rows"] for record in records if record["stage"] == entity
        )

        if observed != expected:
            raise RuntimeError(f"{entity}: historical row count mismatch.")

    return records


def register_materialized_history(
    connection: duckdb.DuckDBPyConnection,
    history_config: dict[str, Any],
    output_directory: Path,
) -> None:
    """Integrate historical intermediates using existing fallbacks."""

    global_path = sql_literal((output_directory / "global.parquet").as_posix())

    user_path = sql_literal((output_directory / "user" / "*.parquet").as_posix())

    movie_path = sql_literal((output_directory / "movie" / "*.parquet").as_posix())

    projection = build_feature_projection(history_config)

    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW
            optimized_train_history_features AS

        WITH historical_statistics AS (
            SELECT
                r.*,

                u.* EXCLUDE (
                    userId,
                    movieId,
                    timestamp
                ),

                m.* EXCLUDE (
                    userId,
                    movieId,
                    timestamp
                ),

                g.* EXCLUDE (
                    timestamp
                )

            FROM train_split r

            INNER JOIN read_parquet({user_path}) u

                ON r.userId = u.userId
                AND r.movieId = u.movieId
                AND r.timestamp = u.timestamp

            INNER JOIN read_parquet({movie_path}) m

                ON r.userId = m.userId
                AND r.movieId = m.movieId
                AND r.timestamp = m.timestamp

            INNER JOIN read_parquet({global_path}) g

                ON r.timestamp = g.timestamp
        )

        SELECT
            {projection}

        FROM historical_statistics
    """)
