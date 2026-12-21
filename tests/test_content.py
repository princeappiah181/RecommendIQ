"""Unit tests for movie content feature engineering."""

import duckdb
import pytest

from src.features.content import (
    CONTENT_FEATURES,
    GENRE_FEATURES,
    STATIC_CONTENT_FEATURES,
    attach_content_features,
    build_movie_content,
    genre_feature_name,
    validate_content_config,
)
from src.features.history import load_feature_config


@pytest.fixture
def content_config():
    """Provide content feature configuration."""

    return load_feature_config()["content"]


@pytest.fixture
def connection():
    """Create controlled movie metadata."""

    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE movies (
                movieId INTEGER,
                title VARCHAR,
                genres VARCHAR
            )
        """)

        con.execute("""
            INSERT INTO movies VALUES
                (
                    1,
                    'Toy Story (1995)',
                    'Adventure|Animation|Children|Comedy|Fantasy'
                ),
                (
                    2,
                    'The Matrix (1999)',
                    'Action|Sci-Fi|Thriller'
                ),
                (
                    3,
                    'Unknown Movie',
                    '(no genres listed)'
                ),
                (
                    4,
                    'Future Movie (2023)',
                    'Drama'
                ),
                (
                    5,
                    'Invalid Year (9999)',
                    'Comedy'
                ),
                (
                    6,
                    NULL,
                    NULL
                ),
                (
                    7,
                    'Classic Movie (1945)',
                    'Film-Noir|Crime'
                ),
                (
                    8,
                    'Repeated Genre (2000)',
                    'Action|Action'
                )
        """)

        yield con


@pytest.fixture
def content_connection(
    connection,
    content_config,
):
    """Build static content features."""

    build_movie_content(
        connection,
        content_config,
    )

    return connection


@pytest.fixture
def interaction_connection(
    content_connection,
    content_config,
):
    """Attach content to sample interactions."""

    content_connection.execute("""
        CREATE TABLE train_history_features AS
        SELECT *
        FROM (
            VALUES
                (10, 1, 5.0, 1577836800),
                (10, 2, 4.0, 1577836800),
                (10, 3, 3.0, 1577836800),
                (10, 4, 4.0, 1577836800)
        ) AS t(userId, movieId, rating, timestamp)
    """)

    attach_content_features(
        content_connection,
        "train",
        content_config,
    )

    return content_connection


def test_content_configuration(content_config):
    validate_content_config(content_config)


def test_feature_counts():
    assert len(GENRE_FEATURES) == 19
    assert len(STATIC_CONTENT_FEATURES) == 26
    assert len(CONTENT_FEATURES) == 28
    assert len(set(CONTENT_FEATURES)) == 28


def test_genre_feature_name():
    assert genre_feature_name("Sci-Fi") == "genre_sci_fi"

    assert genre_feature_name("Film-Noir") == "genre_film_noir"


def test_release_year(content_connection):
    value = content_connection.execute("""
        SELECT release_year
        FROM movie_content_features
        WHERE movieId = 1
    """).fetchone()[0]

    assert value == 1995


def test_release_decade(content_connection):
    value = content_connection.execute("""
        SELECT release_decade
        FROM movie_content_features
        WHERE movieId = 2
    """).fetchone()[0]

    assert value == 1990


def test_missing_release_year(content_connection):
    result = content_connection.execute("""
        SELECT
            release_year,
            release_decade,
            release_year_is_missing
        FROM movie_content_features
        WHERE movieId = 3
    """).fetchone()

    assert result == (-1, -1, 1)


def test_invalid_release_year(content_connection):
    result = content_connection.execute("""
        SELECT
            release_year,
            release_year_is_missing
        FROM movie_content_features
        WHERE movieId = 5
    """).fetchone()

    assert result == (-1, 1)


def test_genre_encoding(content_connection):
    result = content_connection.execute("""
        SELECT
            genre_adventure,
            genre_animation,
            genre_children,
            genre_comedy,
            genre_fantasy,
            genre_action
        FROM movie_content_features
        WHERE movieId = 1
    """).fetchone()

    assert result == (1, 1, 1, 1, 1, 0)


def test_genre_count(content_connection):
    value = content_connection.execute("""
        SELECT genre_count
        FROM movie_content_features
        WHERE movieId = 1
    """).fetchone()[0]

    assert value == 5


def test_missing_genres(content_connection):
    result = content_connection.execute("""
        SELECT
            genre_count,
            genre_is_missing
        FROM movie_content_features
        WHERE movieId = 3
    """).fetchone()

    assert result == (0, 1)


def test_hyphenated_genres(content_connection):
    result = content_connection.execute("""
        SELECT
            genre_film_noir,
            genre_crime
        FROM movie_content_features
        WHERE movieId = 7
    """).fetchone()

    assert result == (1, 1)


def test_repeated_genres(content_connection):
    result = content_connection.execute("""
        SELECT
            genre_action,
            genre_count
        FROM movie_content_features
        WHERE movieId = 8
    """).fetchone()

    assert result == (1, 1)


def test_title_character_count(content_connection):
    value = content_connection.execute("""
        SELECT title_char_count
        FROM movie_content_features
        WHERE movieId = 1
    """).fetchone()[0]

    assert value == len("Toy Story")


def test_title_word_count(content_connection):
    value = content_connection.execute("""
        SELECT title_word_count
        FROM movie_content_features
        WHERE movieId = 2
    """).fetchone()[0]

    assert value == 2


def test_null_metadata(content_connection):
    result = content_connection.execute("""
        SELECT
            title_char_count,
            title_word_count,
            genre_is_missing,
            release_year_is_missing
        FROM movie_content_features
        WHERE movieId = 6
    """).fetchone()

    assert result == (0, 0, 1, 1)


def test_catalog_record_conservation(
    content_connection,
):
    count = content_connection.execute("""
        SELECT COUNT(*)
        FROM movie_content_features
    """).fetchone()[0]

    assert count == 8


def test_duplicate_movie_rejected(
    connection,
    content_config,
):
    connection.execute("""
        INSERT INTO movies VALUES
            (1, 'Duplicate (2000)', 'Drama')
    """)

    with pytest.raises(
        ValueError,
        match="Duplicate movie",
    ):
        build_movie_content(
            connection,
            content_config,
        )


def test_unknown_genre_rejected(
    connection,
    content_config,
):
    connection.execute("""
        INSERT INTO movies VALUES
            (9, 'Unknown Genre (2000)', 'Unknown')
    """)

    with pytest.raises(
        ValueError,
        match="Unknown genres",
    ):
        build_movie_content(
            connection,
            content_config,
        )


def test_movie_age(interaction_connection):
    value = interaction_connection.execute("""
        SELECT movie_age_years
        FROM train_content_features
        WHERE movieId = 1
    """).fetchone()[0]

    assert value == 25


def test_missing_movie_age(
    interaction_connection,
):
    result = interaction_connection.execute("""
        SELECT
            movie_age_years,
            movie_release_in_future
        FROM train_content_features
        WHERE movieId = 3
    """).fetchone()

    assert result == (-1, 0)


def test_future_release(
    interaction_connection,
):
    result = interaction_connection.execute("""
        SELECT
            movie_age_years,
            movie_release_in_future
        FROM train_content_features
        WHERE movieId = 4
    """).fetchone()

    assert result == (-1, 1)


def test_interaction_record_conservation(
    interaction_connection,
):
    count = interaction_connection.execute("""
        SELECT COUNT(*)
        FROM train_content_features
    """).fetchone()[0]

    assert count == 4


def test_target_preservation(
    interaction_connection,
):
    rows = interaction_connection.execute("""
        SELECT rating
        FROM train_content_features
        ORDER BY movieId
    """).fetchall()

    assert rows == [
        (5.0,),
        (4.0,),
        (3.0,),
        (4.0,),
    ]


def test_no_null_content_features(
    interaction_connection,
):
    condition = " OR ".join(f"{name} IS NULL" for name in CONTENT_FEATURES)

    count = interaction_connection.execute(f"""
        SELECT COUNT(*)
        FROM train_content_features
        WHERE {condition}
    """).fetchone()[0]

    assert count == 0


def test_missing_movie_metadata(
    interaction_connection,
    content_config,
):
    interaction_connection.execute("""
        INSERT INTO train_history_features VALUES
            (10, 999, 4.0, 1577836800)
    """)

    with pytest.raises(
        ValueError,
        match="missing movie metadata",
    ):
        attach_content_features(
            interaction_connection,
            "train",
            content_config,
        )
