"""Point-in-time personalized user-genre affinity features."""

import math
from typing import Any

import duckdb

from src.features.content import GENRES, genre_feature_name

PARTITIONS = ("train", "validation", "test")

AFFINITY_FEATURES = (
    "affinity_genre_count",
    "affinity_seen_genre_count",
    "affinity_unseen_genre_count",
    "affinity_genre_coverage",
    "affinity_support_sum",
    "affinity_support_mean",
    "affinity_support_max",
    "affinity_rating_mean",
    "affinity_rating_min",
    "affinity_rating_max",
    "affinity_rating_std",
    "affinity_rating_weighted",
    "affinity_positive_ratio",
    "affinity_rating_deviation",
    "affinity_is_cold",
)


def validate_affinity_config(
    config: dict[str, Any],
) -> None:
    """Validate user-genre feature configuration."""

    if not config["enabled"]:
        raise ValueError("Genre affinity must be enabled.")

    if config["training_strategy"] != "expanding_window":
        raise ValueError("Invalid training strategy.")

    if config["evaluation_strategy"] != "frozen_training":
        raise ValueError("Invalid evaluation strategy.")

    if not config["exclude_current_timestamp"]:
        raise ValueError("Current timestamp must be excluded.")

    threshold = float(config["positive_rating_threshold"])

    if not 0.5 <= threshold <= 5.0:
        raise ValueError("Invalid positive rating threshold.")

    for name in (
        "rating_alpha",
        "positive_ratio_alpha",
    ):
        value = float(config["smoothing"][name])

        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid smoothing parameter: {name}")

    for name in (
        "missing_genre_coverage",
        "missing_genre_support",
        "missing_genre_std",
    ):
        if float(config["fallback"][name]) != 0:
            raise ValueError(f"Expected zero fallback: {name}")


def build_movie_genre_bridge(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    """Convert multi-hot movie genres into a normalized bridge."""

    queries = []

    for genre_id, genre in enumerate(GENRES):
        column = genre_feature_name(genre)

        queries.append(f"""
            SELECT
                movieId,
                CAST({genre_id} AS UTINYINT) AS genre_id
            FROM movie_content_features
            WHERE {column} = 1
        """)

    union_query = "\nUNION ALL\n".join(queries)

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE
            movie_genre_bridge AS

        {union_query}
    """)


def build_training_genre_history(
    connection: duckdb.DuckDBPyConnection,
    config: dict[str, Any],
) -> None:
    """Build strictly historical training genre statistics."""

    threshold = float(config["positive_rating_threshold"])

    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW
            train_genre_history AS

        WITH expanded_interactions AS (
            SELECT
                r.userId,
                r.movieId,
                r.timestamp,
                r.rating,
                g.genre_id

            FROM train_split r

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


def build_frozen_genre_snapshot(
    connection: duckdb.DuckDBPyConnection,
    config: dict[str, Any],
) -> None:
    """Build user-genre statistics using training data only."""

    threshold = float(config["positive_rating_threshold"])

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE
            user_genre_snapshot AS

        SELECT
            r.userId,
            g.genre_id,

            COUNT(r.rating)
                AS genre_rating_count,

            SUM(r.rating)
                AS genre_rating_sum,

            SUM(
                CAST(
                    r.rating >= {threshold}
                    AS BIGINT
                )
            ) AS genre_positive_count

        FROM train_split r

        INNER JOIN movie_genre_bridge g
            ON r.movieId = g.movieId

        GROUP BY
            r.userId,
            g.genre_id
    """)


def build_evaluation_genre_history(
    connection: duckdb.DuckDBPyConnection,
    partition: str,
) -> None:
    """Attach frozen training genre statistics to evaluation rows."""

    if partition not in ("validation", "test"):
        raise ValueError("Invalid evaluation partition.")

    train_end = connection.execute("""
        SELECT MAX(timestamp)
        FROM train_split
    """).fetchone()[0]

    evaluation_start = connection.execute(f"""
        SELECT MIN(timestamp)
        FROM {partition}_split
    """).fetchone()[0]

    if train_end is None or evaluation_start is None or evaluation_start <= train_end:
        raise ValueError("Invalid temporal evaluation boundaries.")

    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW
            {partition}_genre_history AS

        SELECT
            r.userId,
            r.movieId,
            r.timestamp,
            g.genre_id,

            COALESCE(
                s.genre_rating_count,
                0
            ) AS genre_rating_count,

            COALESCE(
                s.genre_rating_sum,
                0.0
            ) AS genre_rating_sum,

            COALESCE(
                s.genre_positive_count,
                0
            ) AS genre_positive_count

        FROM {partition}_split r

        INNER JOIN movie_genre_bridge g
            ON r.movieId = g.movieId

        LEFT JOIN user_genre_snapshot s
            ON r.userId = s.userId
            AND g.genre_id = s.genre_id
    """)


def build_affinity_features(
    connection: duckdb.DuckDBPyConnection,
    partition: str,
    config: dict[str, Any],
    *,
    genre_history_relation: str | None = None,
    content_relation: str | None = None,
    output_relation: str | None = None,
) -> None:
    """Aggregate genre-level statistics into interaction features."""

    if partition not in PARTITIONS:
        raise ValueError("Invalid affinity partition.")

    genre_history_relation = genre_history_relation or f"{partition}_genre_history"
    content_relation = content_relation or f"{partition}_content_features"
    output_relation = output_relation or f"{partition}_affinity_features"

    for relation in (genre_history_relation, content_relation, output_relation):
        if not relation.isascii() or not relation.isidentifier():
            raise ValueError(f"Invalid relation name: {relation}")

    rating_alpha = float(config["smoothing"]["rating_alpha"])

    ratio_alpha = float(config["smoothing"]["positive_ratio_alpha"])

    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW
            {output_relation} AS

        WITH smoothed_preferences AS (
            SELECT
                g.userId,
                g.movieId,
                g.timestamp,
                g.genre_id,

                COALESCE(
                    g.genre_rating_count,
                    0
                ) AS support,

                (
                    COALESCE(g.genre_rating_sum, 0.0)
                    + {rating_alpha} * c.user_mean_rating
                ) / (
                    COALESCE(g.genre_rating_count, 0)
                    + {rating_alpha}
                ) AS smoothed_rating,

                (
                    COALESCE(g.genre_positive_count, 0)
                    + {ratio_alpha} * c.user_positive_ratio
                ) / (
                    COALESCE(g.genre_rating_count, 0)
                    + {ratio_alpha}
                ) AS smoothed_positive_ratio

            FROM {genre_history_relation} g

            INNER JOIN {content_relation} c
                ON g.userId = c.userId
                AND g.movieId = c.movieId
                AND g.timestamp = c.timestamp
        ),

        aggregated_preferences AS (
            SELECT
                userId,
                movieId,
                timestamp,

                COUNT(*) AS n_genres,

                COUNT(*) FILTER (
                    WHERE support > 0
                ) AS n_seen_genres,

                SUM(support) AS support_sum,

                AVG(support) AS support_mean,

                MAX(support) AS support_max,

                AVG(smoothed_rating)
                    AS rating_mean,

                MIN(smoothed_rating)
                    AS rating_min,

                MAX(smoothed_rating)
                    AS rating_max,

                STDDEV_POP(smoothed_rating)
                    AS rating_std,

                SUM(
                    support * smoothed_rating
                ) / NULLIF(
                    SUM(support),
                    0
                ) AS rating_weighted,

                AVG(smoothed_positive_ratio)
                    AS positive_ratio

            FROM smoothed_preferences

            GROUP BY
                userId,
                movieId,
                timestamp
        )

        SELECT
            c.*,

            CAST(
                COALESCE(a.n_genres, 0)
                AS INTEGER
            ) AS affinity_genre_count,

            CAST(
                COALESCE(a.n_seen_genres, 0)
                AS INTEGER
            ) AS affinity_seen_genre_count,

            CAST(
                COALESCE(a.n_genres, 0)
                - COALESCE(a.n_seen_genres, 0)
                AS INTEGER
            ) AS affinity_unseen_genre_count,

            COALESCE(
                a.n_seen_genres
                / NULLIF(a.n_genres, 0),
                0.0
            ) AS affinity_genre_coverage,

            CAST(
                COALESCE(a.support_sum, 0)
                AS BIGINT
            ) AS affinity_support_sum,

            COALESCE(
                a.support_mean,
                0.0
            ) AS affinity_support_mean,

            CAST(
                COALESCE(a.support_max, 0)
                AS BIGINT
            ) AS affinity_support_max,

            COALESCE(
                a.rating_mean,
                c.user_mean_rating
            ) AS affinity_rating_mean,

            COALESCE(
                a.rating_min,
                c.user_mean_rating
            ) AS affinity_rating_min,

            COALESCE(
                a.rating_max,
                c.user_mean_rating
            ) AS affinity_rating_max,

            COALESCE(
                a.rating_std,
                0.0
            ) AS affinity_rating_std,

            COALESCE(
                a.rating_weighted,
                c.user_mean_rating
            ) AS affinity_rating_weighted,

            COALESCE(
                a.positive_ratio,
                c.user_positive_ratio
            ) AS affinity_positive_ratio,

            COALESCE(
                a.rating_mean,
                c.user_mean_rating
            ) - c.user_mean_rating
                AS affinity_rating_deviation,

            CAST(
                COALESCE(a.n_seen_genres, 0) = 0
                AS UTINYINT
            ) AS affinity_is_cold

        FROM {content_relation} c

        LEFT JOIN aggregated_preferences a
            ON c.userId = a.userId
            AND c.movieId = a.movieId
            AND c.timestamp = a.timestamp
    """)


def build_all_affinity_features(
    connection: duckdb.DuckDBPyConnection,
    config: dict[str, Any],
) -> None:
    """Build training and evaluation user-genre affinity features."""

    validate_affinity_config(config)

    build_movie_genre_bridge(connection)

    build_training_genre_history(
        connection,
        config,
    )

    build_frozen_genre_snapshot(
        connection,
        config,
    )

    for partition in ("validation", "test"):
        build_evaluation_genre_history(
            connection,
            partition,
        )

    for partition in PARTITIONS:
        build_affinity_features(
            connection,
            partition,
            config,
        )
