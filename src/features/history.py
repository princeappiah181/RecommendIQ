"""Point-in-time historical features for RecommendIQ."""

import math
from pathlib import Path
from typing import Any

import duckdb
import yaml

from src.features.statistics import rating_std_expression
from src.utils.config import resolve_path

ENTITY_SUFFIXES = (
    "rating_count",
    "mean_rating",
    "rating_std",
    "min_rating",
    "max_rating",
    "positive_ratio",
    "days_since_last_rating",
    "history_days",
    "is_cold",
)

HISTORICAL_FEATURES = (
    tuple(f"user_{name}" for name in ENTITY_SUFFIXES)
    + tuple(f"movie_{name}" for name in ENTITY_SUFFIXES)
    + (
        "global_rating_count",
        "global_mean_rating",
        "global_positive_ratio",
    )
)

INTERACTION_COLUMNS = (
    "userId",
    "movieId",
    "rating",
    "timestamp",
    "liked",
    "relevance",
)

PARTITIONS = ("train", "validation", "test")


def load_feature_config(
    path: str | Path = "configs/features.yaml",
) -> dict[str, Any]:
    """Load and validate feature configuration."""

    with resolve_path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise TypeError("Feature configuration must be a mapping.")

    if "features" not in config:
        raise ValueError("Missing features section.")

    config = config["features"]
    history = config["history"]

    if history["training_strategy"] != "expanding_window":
        raise ValueError("Unsupported training strategy.")

    if history["evaluation_strategy"] != "frozen_training":
        raise ValueError("Unsupported evaluation strategy.")

    if not history["exclude_current_timestamp"]:
        raise ValueError("Current timestamps must be excluded.")

    threshold = float(history["positive_rating_threshold"])

    if not 0.5 <= threshold <= 5.0:
        raise ValueError("Invalid positive rating threshold.")

    seconds = float(history["seconds_per_day"])

    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid seconds per day.")

    fallback = history["fallback"]

    mean = float(fallback["initial_mean_rating"])
    ratio = float(fallback["initial_positive_ratio"])
    std = float(fallback["initial_rating_std"])
    recency = float(fallback["missing_recency_days"])

    if not 0.5 <= mean <= 5.0:
        raise ValueError("Invalid fallback mean.")

    if not 0 <= ratio <= 1:
        raise ValueError("Invalid fallback positive ratio.")

    if not math.isfinite(std) or std < 0:
        raise ValueError("Invalid fallback standard deviation.")

    if not math.isfinite(recency) or recency >= 0:
        raise ValueError("Missing recency must be negative.")

    return config


def historical_window(
    entity_column: str | None = None,
) -> str:
    """Construct a strictly historical SQL window."""

    if entity_column not in {
        None,
        "userId",
        "movieId",
    }:
        raise ValueError("Unsupported historical entity.")

    partition = f"PARTITION BY {entity_column}" if entity_column else ""

    return (
        f"{partition} ORDER BY timestamp "
        "RANGE BETWEEN UNBOUNDED PRECEDING "
        "AND 1 PRECEDING"
    )


def entity_aggregations(
    prefix: str,
    threshold: float,
    window: str | None = None,
) -> str:
    """Generate historical entity aggregation expressions."""

    if prefix not in {"user", "movie"}:
        raise ValueError("Invalid entity prefix.")

    over = f" OVER ({window})" if window is not None else ""

    expressions = [
        f"COUNT(rating){over} AS {prefix}_rating_count",
        f"AVG(rating){over} AS {prefix}_mean_rating",
        f"{rating_std_expression(window)} AS {prefix}_rating_std",
        f"MIN(rating){over} AS {prefix}_min_rating",
        f"MAX(rating){over} AS {prefix}_max_rating",
        (
            f"AVG(CAST(rating >= {float(threshold)} AS DOUBLE))"
            f"{over} AS {prefix}_positive_ratio"
        ),
        f"MIN(timestamp){over} AS {prefix}_first_timestamp",
        f"MAX(timestamp){over} AS {prefix}_last_timestamp",
    ]

    return ",\n".join(expressions)


def global_aggregations(
    threshold: float,
    window: str | None = None,
) -> str:
    """Generate historical population-level statistics."""

    over = f" OVER ({window})" if window else ""

    return f"""
        COUNT(rating){over}
            AS global_rating_count,

        AVG(rating){over}
            AS global_mean_rating,

        AVG(
            CAST(rating >= {float(threshold)} AS DOUBLE)
        ){over}
            AS global_positive_ratio
    """


def build_feature_projection(
    history_config: dict[str, Any],
) -> str:
    """Apply fallback policies and derive temporal features."""

    fallback = history_config["fallback"]

    initial_mean = float(fallback["initial_mean_rating"])

    initial_ratio = float(fallback["initial_positive_ratio"])

    initial_std = float(fallback["initial_rating_std"])

    missing_recency = float(fallback["missing_recency_days"])

    seconds_per_day = float(history_config["seconds_per_day"])

    global_mean = f"COALESCE(global_mean_rating, {initial_mean})"

    global_ratio = f"COALESCE(global_positive_ratio, {initial_ratio})"

    columns = list(INTERACTION_COLUMNS)

    for prefix in ("user", "movie"):
        count = f"COALESCE({prefix}_rating_count, 0)"

        columns.extend(
            [
                f"""
            CAST({count} AS BIGINT)
                AS {prefix}_rating_count
            """,
                f"""
            COALESCE(
                {prefix}_mean_rating,
                {global_mean}
            ) AS {prefix}_mean_rating
            """,
                f"""
            COALESCE(
                {prefix}_rating_std,
                {initial_std}
            ) AS {prefix}_rating_std
            """,
                f"""
            COALESCE(
                {prefix}_min_rating,
                {global_mean}
            ) AS {prefix}_min_rating
            """,
                f"""
            COALESCE(
                {prefix}_max_rating,
                {global_mean}
            ) AS {prefix}_max_rating
            """,
                f"""
            COALESCE(
                {prefix}_positive_ratio,
                {global_ratio}
            ) AS {prefix}_positive_ratio
            """,
                f"""
            COALESCE(
                (
                    timestamp
                    - {prefix}_last_timestamp
                ) / {seconds_per_day},
                {missing_recency}
            ) AS {prefix}_days_since_last_rating
            """,
                f"""
            COALESCE(
                (
                    {prefix}_last_timestamp
                    - {prefix}_first_timestamp
                ) / {seconds_per_day},
                0.0
            ) AS {prefix}_history_days
            """,
                f"""
            CAST({count} = 0 AS UTINYINT)
                AS {prefix}_is_cold
            """,
            ]
        )

    columns.extend(
        [
            """
        CAST(
            COALESCE(global_rating_count, 0) AS BIGINT
        ) AS global_rating_count
        """,
            f"{global_mean} AS global_mean_rating",
            f"{global_ratio} AS global_positive_ratio",
        ]
    )

    return ",\n".join(columns)


def build_training_history(
    connection: duckdb.DuckDBPyConnection,
    history_config: dict[str, Any],
) -> None:
    """Create expanding-window training features."""

    threshold = float(history_config["positive_rating_threshold"])

    user_window = historical_window("userId")
    movie_window = historical_window("movieId")
    global_window = historical_window()

    user_stats = entity_aggregations(
        "user",
        threshold,
        user_window,
    )

    movie_stats = entity_aggregations(
        "movie",
        threshold,
        movie_window,
    )

    global_stats = global_aggregations(
        threshold,
        global_window,
    )

    projection = build_feature_projection(history_config)

    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW
            train_history_features AS

        WITH historical_statistics AS (
            SELECT
                *,
                {user_stats},
                {movie_stats},
                {global_stats}
            FROM train_split
        )

        SELECT
            {projection}
        FROM historical_statistics
    """)


def build_frozen_snapshots(
    connection: duckdb.DuckDBPyConnection,
    history_config: dict[str, Any],
) -> None:
    """Create evaluation snapshots from training only."""

    threshold = float(history_config["positive_rating_threshold"])

    user_stats = entity_aggregations(
        "user",
        threshold,
    )

    movie_stats = entity_aggregations(
        "movie",
        threshold,
    )

    global_stats = global_aggregations(threshold)

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE
            user_history_snapshot AS

        SELECT
            userId,
            {user_stats}
        FROM train_split
        GROUP BY userId
    """)

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE
            movie_history_snapshot AS

        SELECT
            movieId,
            {movie_stats}
        FROM train_split
        GROUP BY movieId
    """)

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE
            global_history_snapshot AS

        SELECT
            {global_stats}
        FROM train_split
    """)


def build_evaluation_history(
    connection: duckdb.DuckDBPyConnection,
    partition: str,
    history_config: dict[str, Any],
) -> None:
    """Build frozen historical features for evaluation."""

    if partition not in {"validation", "test"}:
        raise ValueError("Expected validation or test partition.")

    train_end = connection.execute("""
        SELECT MAX(timestamp)
        FROM train_split
    """).fetchone()[0]

    evaluation_start = connection.execute(f"""
        SELECT MIN(timestamp)
        FROM {partition}_split
    """).fetchone()[0]

    if train_end is None or evaluation_start is None or train_end >= evaluation_start:
        raise ValueError("Evaluation must occur after training.")

    projection = build_feature_projection(history_config)

    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW
            {partition}_history_features AS

        WITH historical_statistics AS (
            SELECT
                e.*,
                u.* EXCLUDE (userId),
                m.* EXCLUDE (movieId),
                g.*
            FROM {partition}_split e

            LEFT JOIN user_history_snapshot u
                ON e.userId = u.userId

            LEFT JOIN movie_history_snapshot m
                ON e.movieId = m.movieId

            CROSS JOIN global_history_snapshot g
        )

        SELECT
            {projection}
        FROM historical_statistics
    """)


def build_all_history_features(
    connection: duckdb.DuckDBPyConnection,
    history_config: dict[str, Any],
) -> None:
    """Register training and evaluation feature views."""

    build_training_history(
        connection,
        history_config,
    )

    build_frozen_snapshots(
        connection,
        history_config,
    )

    for partition in ("validation", "test"):
        build_evaluation_history(
            connection,
            partition,
            history_config,
        )
