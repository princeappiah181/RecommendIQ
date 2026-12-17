"""Unit tests for exploratory analysis functions."""

import duckdb
import pytest

from src.analysis.eda import (
    build_activity_tables,
    calculate_sparsity,
    cold_start_summary,
    dataset_summary,
    genre_statistics,
    popularity_concentration,
    rating_distribution,
    target_distribution,
)


@pytest.fixture
def connection():
    """Create a small analytical dataset."""

    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE ratings (
                userId INTEGER,
                movieId INTEGER,
                rating FLOAT,
                timestamp BIGINT
            )
        """)

        con.execute("""
            INSERT INTO ratings VALUES
                (1, 10, 5.0, 1600000000),
                (1, 20, 3.0, 1600000100),
                (2, 10, 4.0, 1600000200),
                (2, 30, 2.0, 1600000300)
        """)

        con.execute("""
            CREATE TABLE movies (
                movieId INTEGER,
                title VARCHAR,
                genres VARCHAR
            )
        """)

        con.execute("""
            INSERT INTO movies VALUES
                (10, 'Movie A', 'Action|Drama'),
                (20, 'Movie B', 'Comedy'),
                (30, 'Movie C', 'Action'),
                (40, 'Movie D', 'Drama')
        """)

        build_activity_tables(con)

        yield con


def test_calculate_sparsity():
    result = calculate_sparsity(2, 4, 4)

    assert result["possible_interactions"] == 8
    assert result["density"] == pytest.approx(0.5)
    assert result["sparsity"] == pytest.approx(0.5)


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        calculate_sparsity(0, 4, 4)


def test_invalid_interaction_count():
    with pytest.raises(ValueError):
        calculate_sparsity(2, 4, 10)


def test_dataset_summary(connection):
    result = dataset_summary(connection)

    assert result["n_ratings"] == 4
    assert result["n_users"] == 2
    assert result["n_movies"] == 4
    assert result["n_rated_movies"] == 3
    assert result["n_unrated_movies"] == 1
    assert result["mean_rating"] == pytest.approx(3.5)


def test_rating_distribution(connection):
    result = rating_distribution(connection)

    assert result["n_ratings"].sum() == 4
    assert result["percentage"].sum() == pytest.approx(100)


def test_target_distribution(connection):
    result = target_distribution(connection, 4.0)

    positive = result.loc[result["liked"] == 1, "n_ratings"].iloc[0]

    assert positive == 2


def test_user_activity(connection):
    result = connection.execute("""
        SELECT n_ratings
        FROM user_activity
        ORDER BY userId
    """).fetchall()

    assert result == [(2,), (2,)]


def test_unrated_movie_retained(connection):
    result = connection.execute("""
        SELECT n_ratings, mean_rating
        FROM movie_popularity
        WHERE movieId = 40
    """).fetchone()

    assert result == (0, None)


def test_genre_statistics(connection):
    result = genre_statistics(connection)

    action = result.loc[result["genre"] == "Action"].iloc[0]

    assert action["n_ratings"] == 3

    assert action["mean_rating"] == pytest.approx(11 / 3)


def test_popularity_concentration(connection):
    result = popularity_concentration(connection, [25])

    assert result.iloc[0]["n_movies"] == 1

    assert result.iloc[0]["rating_share_percent"] == pytest.approx(50)


def test_cold_start_summary(connection):
    result = cold_start_summary(
        connection,
        user_threshold=2,
        movie_threshold=1,
    )

    counts = dict(
        zip(
            result["category"],
            result["n_entities"],
            strict=True,
        )
    )

    assert counts["limited_history_users"] == 2
    assert counts["limited_history_rated_movies"] == 2
    assert counts["unrated_movies"] == 1
