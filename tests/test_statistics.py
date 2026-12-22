"""Tests for reproducible rating statistics."""

import statistics

import duckdb
import pytest

from src.features.statistics import rating_std_expression


@pytest.mark.parametrize(
    "ratings",
    [
        [4.0],
        [4.0, 4.0, 4.0],
        [0.5, 5.0],
        [3.5, 4.0, 4.5],
        [0.5, 1.0, 1.5, 2.0, 5.0],
        [4.0] * 10000,
        [4.0] * 10000 + [4.5],
        [0.5, 5.0] * 10000,
    ],
)
def test_population_std(ratings):
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE ratings (
                rating DOUBLE
            )
        """)

        con.executemany(
            "INSERT INTO ratings VALUES (?)",
            [(rating,) for rating in ratings],
        )

        expression = rating_std_expression()

        observed = con.execute(f"""
            SELECT {expression}
            FROM ratings
        """).fetchone()[0]

        expected = statistics.pstdev(ratings)

        assert observed == pytest.approx(
            expected,
            rel=1e-12,
            abs=1e-12,
        )


def test_empty_history():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE ratings (
                rating DOUBLE
            )
        """)

        expression = rating_std_expression()

        result = con.execute(f"""
            SELECT {expression}
            FROM ratings
        """).fetchone()[0]

        assert result is None


def test_strict_timestamp_exclusion():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE ratings (
                timestamp BIGINT,
                rating DOUBLE
            )
        """)

        con.execute("""
            INSERT INTO ratings VALUES
                (100, 4.0),
                (200, 3.0),
                (200, 5.0),
                (300, 4.5)
        """)

        window = """
            ORDER BY timestamp
            RANGE BETWEEN UNBOUNDED PRECEDING
                AND 1 PRECEDING
        """

        expression = rating_std_expression(window)

        rows = con.execute(f"""
            SELECT
                timestamp,
                {expression} AS rating_std
            FROM ratings
            ORDER BY timestamp, rating
        """).fetchall()

        assert rows[0][1] is None
        assert rows[1][1] == 0.0
        assert rows[2][1] == 0.0

        assert rows[3][1] == pytest.approx(statistics.pstdev([4.0, 3.0, 5.0]))


def test_thread_independence():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE ratings AS
            SELECT
                CAST(
                    (i % 10 + 1) / 2.0
                    AS DOUBLE
                ) AS rating
            FROM range(100000) AS t(i)
        """)

        expression = rating_std_expression()

        results = []

        for threads in (1, 2):
            con.execute(f"SET threads = {threads}")

            result = con.execute(f"""
                SELECT {expression}
                FROM ratings
            """).fetchone()[0]

            results.append(result)

        assert results[0] == results[1]


@pytest.mark.parametrize("threads", [1, 2])
def test_historical_window_reproducibility(threads):
    with duckdb.connect() as con:
        con.execute(f"SET threads = {threads}")

        con.execute("""
            CREATE TABLE ratings AS
            SELECT
                i AS interaction_id,
                i % 17 AS userId,
                i // 100 AS timestamp,
                CAST(
                    CASE
                        WHEN i % 997 = 0 THEN 4.5
                        ELSE 4.0
                    END AS DOUBLE
                ) AS rating
            FROM range(100000) AS t(i)
        """)

        window = """
            PARTITION BY userId
            ORDER BY timestamp
            RANGE BETWEEN UNBOUNDED PRECEDING
                AND 1 PRECEDING
        """

        expression = rating_std_expression(window)

        rows = con.execute(f"""
            SELECT
                userId,
                timestamp,
                rating,
                {expression} AS observed_std
            FROM ratings
            ORDER BY userId, timestamp, interaction_id
        """).fetchall()

        from itertools import groupby

        for _, user_rows in groupby(
            rows,
            key=lambda row: row[0],
        ):
            history = []

            for _, timestamp_rows in groupby(
                user_rows,
                key=lambda row: row[1],
            ):
                group = list(timestamp_rows)

                expected = statistics.pstdev(history) if history else None

                for row in group:
                    observed = row[3]

                    if expected is None:
                        assert observed is None
                    else:
                        assert observed == pytest.approx(
                            expected,
                            rel=1e-12,
                            abs=1e-12,
                        )

                history.extend(row[2] for row in group)


def test_named_window_with_frame():
    """Verify support for framed named SQL windows."""

    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE ratings (
                timestamp BIGINT,
                rating DOUBLE
            )
        """)

        con.execute("""
            INSERT INTO ratings VALUES
                (100, 4.0),
                (200, 3.0),
                (200, 5.0),
                (300, 4.5)
        """)

        expression = rating_std_expression("history_window")

        rows = con.execute(f"""
            SELECT
                timestamp,
                {expression} AS observed_std
            FROM ratings

            WINDOW history_window AS (
                ORDER BY timestamp
                RANGE BETWEEN UNBOUNDED PRECEDING
                    AND 1 PRECEDING
            )

            ORDER BY timestamp, rating
        """).fetchall()

        assert rows[0][1] is None
        assert rows[1][1] == 0.0
        assert rows[2][1] == 0.0

        assert rows[3][1] == pytest.approx(
            statistics.pstdev([4.0, 3.0, 5.0]),
            rel=1e-12,
            abs=1e-12,
        )
