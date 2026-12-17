"""Exploratory data analysis for RecommendIQ."""

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml

from src.data.ingest import create_connection
from src.data.validate import register_tables, verify_manifest
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_eda_config(
    path: str | Path = "configs/eda.yaml",
) -> dict[str, Any]:
    """Load exploratory analysis configuration."""

    with resolve_path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise TypeError("EDA configuration must be a mapping.")

    if "eda" not in config:
        raise ValueError("Missing EDA configuration section.")

    return config["eda"]


def calculate_sparsity(
    n_users: int,
    n_movies: int,
    n_ratings: int,
) -> dict[str, Any]:
    """Calculate interaction matrix density and sparsity."""

    if n_users <= 0 or n_movies <= 0:
        raise ValueError("User and movie counts must be positive.")

    possible = n_users * n_movies

    if not 0 <= n_ratings <= possible:
        raise ValueError("Invalid number of observed interactions.")

    density = n_ratings / possible

    return {
        "possible_interactions": possible,
        "observed_interactions": n_ratings,
        "density": density,
        "sparsity": 1.0 - density,
        "density_percent": density * 100,
        "sparsity_percent": (1.0 - density) * 100,
    }


def dataset_summary(
    connection: duckdb.DuckDBPyConnection,
) -> dict[str, Any]:
    """Generate dataset-level summary statistics."""

    row = connection.execute("""
        SELECT
            COUNT(*) AS n_ratings,
            COUNT(DISTINCT userId) AS n_users,
            COUNT(DISTINCT movieId) AS n_rated_movies,
            MIN(rating) AS min_rating,
            MAX(rating) AS max_rating,
            AVG(rating) AS mean_rating,
            STDDEV_POP(rating) AS std_rating,
            MIN(timestamp) AS first_timestamp,
            MAX(timestamp) AS last_timestamp
        FROM ratings
    """).fetchone()

    n_movies = connection.execute("SELECT COUNT(*) FROM movies").fetchone()[0]

    summary = {
        "n_ratings": row[0],
        "n_users": row[1],
        "n_movies": n_movies,
        "n_rated_movies": row[2],
        "n_unrated_movies": n_movies - row[2],
        "min_rating": row[3],
        "max_rating": row[4],
        "mean_rating": row[5],
        "std_rating": row[6],
        "first_rating_date": datetime.fromtimestamp(row[7], tz=UTC).isoformat(),
        "last_rating_date": datetime.fromtimestamp(row[8], tz=UTC).isoformat(),
        "mean_ratings_per_user": row[0] / row[1],
        "mean_ratings_per_catalog_movie": row[0] / n_movies,
    }

    summary.update(calculate_sparsity(row[1], n_movies, row[0]))

    return summary


def build_activity_tables(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    """Create reusable aggregated analytical tables."""

    connection.execute("""
        CREATE OR REPLACE TEMP TABLE user_activity AS
        SELECT
            userId,
            COUNT(*) AS n_ratings,
            AVG(rating) AS mean_rating,
            MIN(timestamp) AS first_timestamp,
            MAX(timestamp) AS last_timestamp
        FROM ratings
        GROUP BY userId
    """)

    connection.execute("""
        CREATE OR REPLACE TEMP TABLE movie_popularity AS
        WITH aggregated AS (
            SELECT
                movieId,
                COUNT(*) AS n_ratings,
                AVG(rating) AS mean_rating
            FROM ratings
            GROUP BY movieId
        )
        SELECT
            m.movieId,
            m.title,
            m.genres,
            COALESCE(a.n_ratings, 0) AS n_ratings,
            a.mean_rating
        FROM movies m
        LEFT JOIN aggregated a
            ON m.movieId = a.movieId
    """)


def rating_distribution(
    connection: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:
    """Calculate rating frequencies and percentages."""

    return connection.execute("""
        SELECT
            rating,
            COUNT(*) AS n_ratings,
            100.0 * COUNT(*) /
                SUM(COUNT(*)) OVER () AS percentage
        FROM ratings
        GROUP BY rating
        ORDER BY rating
    """).df()


def target_distribution(
    connection: duckdb.DuckDBPyConnection,
    threshold: float = 4.0,
) -> pd.DataFrame:
    """Calculate observed preference class distribution."""

    return connection.execute(
        """
        SELECT
            CAST(rating >= ? AS INTEGER) AS liked,
            COUNT(*) AS n_ratings,
            100.0 * COUNT(*) /
                SUM(COUNT(*)) OVER () AS percentage
        FROM ratings
        GROUP BY liked
        ORDER BY liked
        """,
        [threshold],
    ).df()


def activity_summary(
    connection: duckdb.DuckDBPyConnection,
    table: str,
) -> pd.DataFrame:
    """Summarize user activity or movie popularity."""

    if table not in {"user_activity", "movie_popularity"}:
        raise ValueError(f"Unsupported activity table: {table}")

    return connection.execute(f"""
        SELECT
            COUNT(*) AS n_entities,
            MIN(n_ratings) AS minimum,
            AVG(n_ratings) AS mean,
            MEDIAN(n_ratings) AS median,
            STDDEV_POP(n_ratings) AS std,
            QUANTILE_CONT(n_ratings, 0.25) AS q25,
            QUANTILE_CONT(n_ratings, 0.75) AS q75,
            QUANTILE_CONT(n_ratings, 0.90) AS q90,
            QUANTILE_CONT(n_ratings, 0.95) AS q95,
            QUANTILE_CONT(n_ratings, 0.99) AS q99,
            MAX(n_ratings) AS maximum
        FROM {table}
    """).df()


def monthly_activity(
    connection: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:
    """Analyze monthly rating activity."""

    return connection.execute("""
        SELECT
            DATE_TRUNC(
                'month',
                TO_TIMESTAMP(timestamp) AT TIME ZONE 'UTC'
            ) AS month,
            COUNT(*) AS n_ratings,
            COUNT(DISTINCT userId) AS active_users,
            AVG(rating) AS mean_rating
        FROM ratings
        GROUP BY month
        ORDER BY month
    """).df()


def genre_statistics(
    connection: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:
    """Calculate interaction-weighted genre statistics."""

    return connection.execute("""
        WITH expanded AS (
            SELECT
                movieId,
                UNNEST(
                    STRING_SPLIT(genres, '|')
                ) AS genre,
                n_ratings,
                mean_rating
            FROM movie_popularity
        )
        SELECT
            genre,
            COUNT(*) AS n_movies,
            SUM(n_ratings) AS n_ratings,
            SUM(n_ratings * mean_rating)
                / NULLIF(SUM(n_ratings), 0)
                AS mean_rating
        FROM expanded
        GROUP BY genre
        ORDER BY n_ratings DESC
    """).df()


def popularity_concentration(
    connection: duckdb.DuckDBPyConnection,
    percentages: list[int],
) -> pd.DataFrame:
    """Measure how strongly ratings concentrate on top movies."""

    popularity = connection.execute("""
        SELECT n_ratings
        FROM movie_popularity
        ORDER BY n_ratings DESC, movieId
    """).df()

    n_movies = len(popularity)
    total_ratings = popularity["n_ratings"].sum()

    rows = []

    for percentage in percentages:
        if not 0 < percentage <= 100:
            raise ValueError("Percentage must be in (0, 100].")

        n_top = (n_movies * percentage + 99) // 100

        top_ratings = popularity["n_ratings"].head(n_top).sum()

        rows.append(
            {
                "top_movie_percent": percentage,
                "n_movies": n_top,
                "n_ratings": int(top_ratings),
                "rating_share_percent": (
                    100 * top_ratings / total_ratings if total_ratings else 0.0
                ),
            }
        )

    return pd.DataFrame(rows)


def cold_start_summary(
    connection: duckdb.DuckDBPyConnection,
    user_threshold: int,
    movie_threshold: int,
) -> pd.DataFrame:
    """Summarize limited-history users and movies."""

    return connection.execute(
        """
        SELECT
            'limited_history_users' AS category,
            COUNT(*) FILTER (
                WHERE n_ratings <= ?
            ) AS n_entities,
            COUNT(*) AS total_entities
        FROM user_activity

        UNION ALL

        SELECT
            'limited_history_rated_movies',
            COUNT(*) FILTER (
                WHERE n_ratings BETWEEN 1 AND ?
            ),
            COUNT(*)
        FROM movie_popularity

        UNION ALL

        SELECT
            'unrated_movies',
            COUNT(*) FILTER (
                WHERE n_ratings = 0
            ),
            COUNT(*)
        FROM movie_popularity
        """,
        [user_threshold, movie_threshold],
    ).df()


def tag_summary(
    connection: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:
    """Summarize tag availability and coverage."""

    return connection.execute("""
        SELECT
            COUNT(*) AS n_tags,
            COUNT(DISTINCT userId) AS tagging_users,
            COUNT(DISTINCT movieId) AS tagged_movies,
            COUNT(DISTINCT LOWER(TRIM(tag))) AS unique_tags,
            100.0 * COUNT(DISTINCT movieId) /
                (SELECT COUNT(*) FROM movies)
                AS movie_coverage_percent
        FROM tags
    """).df()


def run_eda(
    data_config: dict[str, Any],
    eda_config: dict[str, Any],
) -> dict[str, Any]:
    """Execute the complete exploratory analysis pipeline."""

    start = time.perf_counter()

    processed_dir = resolve_path(data_config["paths"]["processed_dir"])

    report_dir = resolve_path(data_config["paths"]["report_dir"])

    output_dir = resolve_path(eda_config["output_dir"])
    tables_dir = resolve_path(eda_config["tables_dir"])

    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "eda_manifest.json"
    manifest_path.unlink(missing_ok=True)

    validation_path = report_dir / "validation_report.json"

    validation = json.loads(validation_path.read_text(encoding="utf-8"))

    if validation["summary"]["status"] != "passed":
        raise ValueError("Dataset has not passed validation.")

    integrity_checks = verify_manifest(processed_dir, report_dir)

    if not all(check["passed"] for check in integrity_checks):
        raise ValueError("Dataset integrity verification failed.")

    logger.info("Starting exploratory data analysis")

    with create_connection(data_config) as connection:
        register_tables(connection, processed_dir)
        build_activity_tables(connection)

        summary = dataset_summary(connection)

        threshold = float(eda_config["positive_rating_threshold"])

        cold = eda_config["cold_start"]
        popularity = eda_config["popularity"]

        tables = {
            "rating_distribution": rating_distribution(connection),
            "target_distribution": target_distribution(connection, threshold),
            "user_activity": connection.execute("""
                SELECT *
                FROM user_activity
                ORDER BY userId
            """).df(),
            "movie_popularity": connection.execute("""
                SELECT *
                FROM movie_popularity
                ORDER BY n_ratings DESC, movieId
            """).df(),
            "user_activity_summary": activity_summary(connection, "user_activity"),
            "movie_popularity_summary": activity_summary(
                connection, "movie_popularity"
            ),
            "monthly_activity": monthly_activity(connection),
            "genre_statistics": genre_statistics(connection),
            "popularity_concentration": popularity_concentration(
                connection,
                popularity["concentration_percentages"],
            ),
            "cold_start_summary": cold_start_summary(
                connection,
                cold["user_max_interactions"],
                cold["movie_max_interactions"],
            ),
            "tag_summary": tag_summary(connection),
        }

    for name, frame in tables.items():
        destination = tables_dir / f"{name}.csv"

        frame.to_csv(destination, index=False)

        logger.info(
            "Saved %s | rows=%s",
            destination.name,
            f"{len(frame):,}",
        )

    summary_path = output_dir / "dataset_summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "project": data_config["project"]["name"],
        "dataset": data_config["dataset"]["name"],
        "created_at": datetime.now(UTC).isoformat(),
        "status": "success",
        "positive_rating_threshold": threshold,
        "tables": {name: len(frame) for name, frame in tables.items()},
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "EDA completed in %.2f seconds",
        manifest["elapsed_seconds"],
    )

    return manifest


def main() -> None:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(description="Run MovieLens exploratory analysis.")

    parser.add_argument(
        "--data-config",
        default="configs/data.yaml",
    )

    parser.add_argument(
        "--eda-config",
        default="configs/eda.yaml",
    )

    args = parser.parse_args()

    run_eda(
        load_config(args.data_config),
        load_eda_config(args.eda_config),
    )


if __name__ == "__main__":
    main()
