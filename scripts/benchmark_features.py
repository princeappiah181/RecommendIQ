"""Profile full-dataset feature engineering workloads."""

import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from src.data.ingest import create_connection
from src.features.affinity import build_movie_genre_bridge
from src.features.content import build_movie_content
from src.features.history import load_feature_config
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)

PARTITIONS = ("train", "validation", "test")
GIB = 1024**3


def get_storage_summary() -> dict:
    """Inspect available project storage."""

    usage = shutil.disk_usage(resolve_path("."))

    return {
        "total_gib": round(usage.total / GIB, 4),
        "used_gib": round(usage.used / GIB, 4),
        "free_gib": round(usage.free / GIB, 4),
    }


def get_duckdb_settings(
    connection: duckdb.DuckDBPyConnection,
) -> dict:
    """Inspect relevant DuckDB runtime settings."""

    settings = (
        "threads",
        "memory_limit",
        "temp_directory",
        "max_temp_directory_size",
        "preserve_insertion_order",
    )

    placeholders = ", ".join("?" for _ in settings)

    rows = connection.execute(
        f"""
        SELECT name, value
        FROM duckdb_settings()
        WHERE name IN ({placeholders})
        ORDER BY name
        """,
        list(settings),
    ).fetchall()

    return dict(rows)


def profile_partition(
    connection: duckdb.DuckDBPyConnection,
    partition: str,
) -> dict:
    """Profile interaction counts and genre expansion."""

    if partition not in PARTITIONS:
        raise ValueError("Invalid partition.")

    start = time.perf_counter()

    path = resolve_path(f"data/processed/splits/{partition}.parquet")

    if not path.is_file():
        raise FileNotFoundError(path)

    connection.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW {partition}_profile AS

        SELECT *
        FROM read_parquet(
            '{path.as_posix().replace("'", "''")}'
        )
        """
    )

    result = connection.execute(f"""
        SELECT
            COUNT(*) AS interactions,

            COUNT(DISTINCT r.userId)
                AS unique_users,

            COUNT(DISTINCT r.movieId)
                AS unique_movies,

            COUNT(DISTINCT r.timestamp)
                AS unique_timestamps,

            SUM(m.genre_count)
                AS expanded_genre_rows,

            AVG(m.genre_count)
                AS mean_genres,

            MAX(m.genre_count)
                AS maximum_genres,

            COUNT(*) FILTER (
                WHERE m.genre_count = 0
            ) AS missing_genre_interactions,

            COUNT(*) FILTER (
                WHERE m.movieId IS NULL
            ) AS missing_movie_metadata

        FROM {partition}_profile r

        LEFT JOIN movie_content_features m
            ON r.movieId = m.movieId
    """)

    names = [column[0] for column in result.description]

    profile = dict(
        zip(
            names,
            result.fetchone(),
            strict=True,
        )
    )

    if profile["missing_movie_metadata"] != 0:
        raise ValueError(f"{partition}: missing movie metadata.")

    if profile["interactions"] == 0:
        raise ValueError(f"{partition}: empty partition.")

    profile["genre_expansion_factor"] = round(
        profile["expanded_genre_rows"] / profile["interactions"],
        4,
    )

    profile["mean_genres"] = round(
        profile["mean_genres"],
        4,
    )

    profile["input_size_mib"] = round(
        path.stat().st_size / 1024**2,
        4,
    )

    profile["elapsed_seconds"] = round(
        time.perf_counter() - start,
        4,
    )

    return profile


def profile_entity_workloads(
    connection: duckdb.DuckDBPyConnection,
) -> dict:
    """Measure training user and movie history workloads."""

    results = {}

    for entity in ("userId", "movieId"):
        result = connection.execute(f"""
            WITH entity_counts AS (
                SELECT
                    {entity},
                    COUNT(*) AS n

                FROM train_profile

                GROUP BY {entity}
            )

            SELECT
                COUNT(*) AS entities,

                AVG(n) AS mean_interactions,

                MEDIAN(n) AS median_interactions,

                QUANTILE_CONT(n, 0.95)
                    AS p95_interactions,

                QUANTILE_CONT(n, 0.99)
                    AS p99_interactions,

                MAX(n) AS max_interactions

            FROM entity_counts
        """)

        names = [column[0] for column in result.description]

        results[entity] = dict(
            zip(
                names,
                result.fetchone(),
                strict=True,
            )
        )

    return results


def profile_timestamp_groups(
    connection: duckdb.DuckDBPyConnection,
) -> dict:
    """Measure simultaneous training interaction groups."""

    result = connection.execute("""
        WITH timestamp_counts AS (
            SELECT
                timestamp,
                COUNT(*) AS n

            FROM train_profile

            GROUP BY timestamp
        )

        SELECT
            COUNT(*) AS timestamp_groups,

            COUNT(*) FILTER (
                WHERE n > 1
            ) AS simultaneous_groups,

            SUM(n) FILTER (
                WHERE n > 1
            ) AS simultaneous_interactions,

            AVG(n) AS mean_group_size,

            MAX(n) AS maximum_group_size

        FROM timestamp_counts
    """)

    names = [column[0] for column in result.description]

    return dict(
        zip(
            names,
            result.fetchone(),
            strict=True,
        )
    )


def profile_user_genre_workloads(
    connection: duckdb.DuckDBPyConnection,
) -> dict:
    """Profile training user-genre aggregation workloads."""

    result = connection.execute("""
        WITH user_genre_counts AS (
            SELECT
                r.userId,
                g.genre_id,
                COUNT(*) AS n

            FROM train_profile r

            INNER JOIN movie_genre_bridge g
                ON r.movieId = g.movieId

            GROUP BY
                r.userId,
                g.genre_id
        )

        SELECT
            COUNT(*) AS user_genre_pairs,

            COUNT(DISTINCT userId)
                AS unique_users,

            SUM(n) AS expanded_interactions,

            AVG(n) AS mean_support,

            MEDIAN(n) AS median_support,

            QUANTILE_CONT(n, 0.95)
                AS p95_support,

            QUANTILE_CONT(n, 0.99)
                AS p99_support,

            MAX(n) AS maximum_support

        FROM user_genre_counts
    """)

    names = [column[0] for column in result.description]

    return dict(
        zip(
            names,
            result.fetchone(),
            strict=True,
        )
    )


def write_report(
    report: dict,
    destination: Path,
) -> None:
    """Write the workload report atomically."""

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = destination.with_suffix(".tmp")

    try:
        temporary.write_text(
            json.dumps(
                report,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        temporary.replace(destination)

    finally:
        temporary.unlink(missing_ok=True)


def run_benchmark() -> dict:
    """Run full-dataset workload diagnostics."""

    start = time.perf_counter()

    config = load_feature_config()

    report = {
        "project": "RecommendIQ",
        "benchmark": "feature_workload_profile",
        "created_at": datetime.now(UTC).isoformat(),
        "duckdb_version": duckdb.__version__,
        "storage_before": get_storage_summary(),
        "partitions": {},
    }

    with create_connection(load_config()) as con:
        report["duckdb_settings"] = get_duckdb_settings(con)

        movie_path = resolve_path("data/processed/movielens/movies.parquet")

        con.execute(f"""
            CREATE TEMP VIEW movies AS

            SELECT *
            FROM read_parquet(
                '{movie_path.as_posix().replace("'", "''")}'
            )
        """)

        LOGGER.info("Building movie metadata.")

        build_movie_content(
            con,
            config["content"],
        )

        build_movie_genre_bridge(con)

        for partition in PARTITIONS:
            LOGGER.info(
                "Profiling partition: %s",
                partition,
            )

            report["partitions"][partition] = profile_partition(
                con,
                partition,
            )

        LOGGER.info("Profiling entity workloads.")

        report["training_entity_workloads"] = profile_entity_workloads(con)

        LOGGER.info("Profiling timestamp groups.")

        report["training_timestamp_groups"] = profile_timestamp_groups(con)

        LOGGER.info("Profiling user-genre workloads.")

        report["training_user_genre_workloads"] = profile_user_genre_workloads(con)

        expected = report["partitions"]["train"]["expanded_genre_rows"]

        observed = report["training_user_genre_workloads"]["expanded_interactions"]

        if expected != observed:
            raise ValueError("Genre expansion counts do not match.")

    report["total_interactions"] = sum(
        profile["interactions"] for profile in report["partitions"].values()
    )

    report["total_expanded_genre_rows"] = sum(
        profile["expanded_genre_rows"] for profile in report["partitions"].values()
    )

    report["storage_after"] = get_storage_summary()

    report["elapsed_seconds"] = round(
        time.perf_counter() - start,
        4,
    )

    report["status"] = "success"

    destination = resolve_path("reports/features/benchmarks/workload_profile.json")

    write_report(
        report,
        destination,
    )

    LOGGER.info(
        "Workload profile saved to %s",
        destination,
    )

    return report


if __name__ == "__main__":
    results = run_benchmark()

    print(
        json.dumps(
            results,
            indent=2,
        )
    )
