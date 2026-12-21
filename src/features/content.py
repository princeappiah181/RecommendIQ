"""Movie metadata and content features for RecommendIQ."""

import re
from typing import Any

import duckdb

from src.data.ingest import sql_literal

GENRES = (
    "Action",
    "Adventure",
    "Animation",
    "Children",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "IMAX",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
)

PARTITIONS = ("train", "validation", "test")


def genre_feature_name(genre: str) -> str:
    """Convert a genre into a stable feature name."""

    normalized = re.sub(
        r"[^a-z0-9]+",
        "_",
        genre.lower(),
    ).strip("_")

    return f"genre_{normalized}"


GENRE_FEATURES = tuple(genre_feature_name(genre) for genre in GENRES)

STATIC_CONTENT_FEATURES = GENRE_FEATURES + (
    "genre_count",
    "genre_is_missing",
    "release_year",
    "release_decade",
    "release_year_is_missing",
    "title_char_count",
    "title_word_count",
)

TEMPORAL_CONTENT_FEATURES = (
    "movie_age_years",
    "movie_release_in_future",
)

CONTENT_FEATURES = STATIC_CONTENT_FEATURES + TEMPORAL_CONTENT_FEATURES


def validate_content_config(
    config: dict[str, Any],
) -> None:
    """Validate content feature configuration."""

    if not config["enabled"]:
        raise ValueError("Content features must be enabled.")

    if tuple(config["genres"]) != GENRES:
        raise ValueError("Unexpected genre vocabulary.")

    year_config = config["release_year"]

    minimum = int(year_config["minimum"])
    maximum = int(year_config["maximum"])
    missing = int(year_config["missing_value"])

    if not 1800 <= minimum <= maximum <= 2100:
        raise ValueError("Invalid release year bounds.")

    if missing >= 0:
        raise ValueError("Missing release year must be negative.")

    if int(config["movie_age"]["missing_value"]) >= 0:
        raise ValueError("Missing movie age must be negative.")


def build_genre_expressions(
    genres: tuple[str, ...],
) -> str:
    """Generate exact-match multi-hot genre expressions."""

    expressions = []

    for genre in genres:
        name = genre_feature_name(genre)
        literal = sql_literal(genre)

        expressions.append(f"""
            CAST(
                LIST_CONTAINS(
                    genre_list,
                    {literal}
                ) AS UTINYINT
            ) AS {name}
        """)

    return ",\n".join(expressions)


def validate_movie_catalog(
    connection: duckdb.DuckDBPyConnection,
    config: dict[str, Any],
) -> None:
    """Validate movie identifiers and genre vocabulary."""

    invalid_ids = connection.execute("""
        SELECT COUNT(*)
        FROM movies
        WHERE movieId IS NULL
            OR movieId <= 0
    """).fetchone()[0]

    if invalid_ids:
        raise ValueError("Invalid movie identifiers.")

    duplicates = connection.execute("""
        SELECT COUNT(*) - COUNT(DISTINCT movieId)
        FROM movies
    """).fetchone()[0]

    if duplicates:
        raise ValueError("Duplicate movie identifiers.")

    allowed = set(config["genres"])

    allowed.add(config["missing_genre_label"])

    observed = connection.execute("""
        SELECT DISTINCT TRIM(genre)
        FROM movies,
        UNNEST(
            STRING_SPLIT(
                COALESCE(genres, ''),
                '|'
            )
        ) AS g(genre)
        WHERE TRIM(genre) != ''
    """).fetchall()

    unknown = {row[0] for row in observed} - allowed

    if unknown:
        raise ValueError(f"Unknown genres: {sorted(unknown)}")


def build_movie_content(
    connection: duckdb.DuckDBPyConnection,
    config: dict[str, Any],
) -> None:
    """Construct static movie metadata features."""

    validate_content_config(config)

    validate_movie_catalog(
        connection,
        config,
    )

    year_config = config["release_year"]

    minimum = int(year_config["minimum"])
    maximum = int(year_config["maximum"])
    missing = int(year_config["missing_value"])

    genre_expressions = build_genre_expressions(GENRES)

    genre_count_expression = " + ".join(GENRE_FEATURES)

    output_columns = ",\n".join(STATIC_CONTENT_FEATURES)

    connection.execute(rf"""
        CREATE OR REPLACE TEMP TABLE
            movie_content_features AS

        WITH parsed_metadata AS (
            SELECT
                movieId,

                TRIM(
                    COALESCE(title, '')
                ) AS original_title,

                TRY_CAST(
                    REGEXP_EXTRACT(
                        TRIM(COALESCE(title, '')),
                        '\(([0-9]{{4}})\)$',
                        1
                    ) AS INTEGER
                ) AS parsed_year,

                LIST_TRANSFORM(
                    STRING_SPLIT(
                        COALESCE(genres, ''),
                        '|'
                    ),
                    lambda x: TRIM(x)
                ) AS genre_list

            FROM movies
        ),

        normalized_metadata AS (
            SELECT
                *,

                CASE
                    WHEN parsed_year BETWEEN
                        {minimum} AND {maximum}
                    THEN parsed_year
                    ELSE NULL
                END AS valid_year,

                TRIM(
                    REGEXP_REPLACE(
                        original_title,
                        '\s*\([0-9]{{4}}\)$',
                        ''
                    )
                ) AS clean_title

            FROM parsed_metadata
        ),

        encoded_metadata AS (
            SELECT
                movieId,

                {genre_expressions},

                COALESCE(
                    valid_year,
                    {missing}
                ) AS release_year,

                CASE
                    WHEN valid_year IS NULL
                    THEN {missing}
                    ELSE CAST(
                        FLOOR(valid_year / 10.0) * 10
                        AS INTEGER
                    )
                END AS release_decade,

                CAST(
                    valid_year IS NULL
                    AS UTINYINT
                ) AS release_year_is_missing,

                LENGTH(clean_title)
                    AS title_char_count,

                CASE
                    WHEN clean_title = ''
                    THEN 0
                    ELSE ARRAY_LENGTH(
                        REGEXP_SPLIT_TO_ARRAY(
                            clean_title,
                            '\s+'
                        )
                    )
                END AS title_word_count

            FROM normalized_metadata
        ),

        counted_metadata AS (
            SELECT
                *,
                CAST(
                    {genre_count_expression}
                    AS INTEGER
                ) AS genre_count

            FROM encoded_metadata
        ),

        final_metadata AS (
            SELECT
                *,
                CAST(
                    genre_count = 0 AS UTINYINT
                ) AS genre_is_missing

            FROM counted_metadata
        )

        SELECT
            movieId,
            {output_columns}

        FROM final_metadata
    """)


def attach_content_features(
    connection: duckdb.DuckDBPyConnection,
    partition: str,
    config: dict[str, Any],
) -> None:
    """Attach static and temporal movie content features."""

    if partition not in PARTITIONS:
        raise ValueError("Unsupported feature partition.")

    missing_age = int(config["movie_age"]["missing_value"])

    missing_movies = connection.execute(f"""
        SELECT COUNT(*)
        FROM {partition}_history_features h

        ANTI JOIN movie_content_features m
            ON h.movieId = m.movieId
    """).fetchone()[0]

    if missing_movies:
        raise ValueError(f"{partition}: missing movie metadata.")

    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW
            {partition}_content_features AS

        WITH joined_metadata AS (
            SELECT
                h.*,
                m.* EXCLUDE (movieId),

                YEAR(
                    TO_TIMESTAMP(h.timestamp)
                    AT TIME ZONE 'UTC'
                ) AS prediction_year

            FROM {partition}_history_features h

            INNER JOIN movie_content_features m
                ON h.movieId = m.movieId
        )

        SELECT
            * EXCLUDE (prediction_year),

            CASE
                WHEN release_year_is_missing = 1
                THEN {missing_age}

                WHEN release_year > prediction_year
                THEN {missing_age}

                ELSE prediction_year - release_year
            END AS movie_age_years,

            CAST(
                release_year_is_missing = 0
                AND release_year > prediction_year
                AS UTINYINT
            ) AS movie_release_in_future

        FROM joined_metadata
    """)


def build_all_content_features(
    connection: duckdb.DuckDBPyConnection,
    config: dict[str, Any],
) -> None:
    """Build movie metadata and attach it to all partitions."""

    build_movie_content(
        connection,
        config,
    )

    for partition in PARTITIONS:
        attach_content_features(
            connection,
            partition,
            config,
        )
