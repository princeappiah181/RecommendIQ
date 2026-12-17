"""Unit tests for MovieLens data validation."""

import duckdb
import pytest

from src.data.validate import (
    count_query,
    make_check,
    summarize_checks,
    validate_ratings,
    validate_schema,
    validate_table,
)
from src.utils.config import load_config


@pytest.fixture
def connection():
    """Create a temporary ratings table."""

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
                (1, 10, 4.5, 1600000000),
                (1, 20, 3.0, 1600000100),
                (2, 10, 5.0, 1600000200)
        """)

        yield con


def test_make_check_pass():
    result = make_check("example", observed=0)

    assert result["passed"] is True


def test_make_check_fail():
    result = make_check("example", observed=5)

    assert result["passed"] is False


def test_valid_schema(connection):
    result = validate_schema(connection, "ratings")

    assert result["passed"] is True


def test_invalid_schema(connection):
    connection.execute("""
        ALTER TABLE ratings
        ADD COLUMN extra VARCHAR
    """)

    result = validate_schema(connection, "ratings")

    assert result["passed"] is False


def test_valid_row_count(connection):
    checks = validate_table(connection, "ratings", expected_count=3)

    assert all(check["passed"] for check in checks)


def test_incorrect_row_count(connection):
    checks = validate_table(connection, "ratings", expected_count=10)

    assert checks[0]["passed"] is False


def test_missing_rating(connection):
    connection.execute("""
        INSERT INTO ratings VALUES
            (3, 10, NULL, 1600000300)
    """)

    checks = validate_table(connection, "ratings", expected_count=4)

    results = {check["check"]: check for check in checks}

    assert results["ratings.rating.nulls"]["observed"] == 1


def test_invalid_rating(connection):
    connection.execute("""
        INSERT INTO ratings VALUES
            (3, 10, 6.0, 1600000300)
    """)

    config = load_config()
    config["validation"]["expected_unique_users"] = 3

    checks = validate_ratings(connection, config)

    results = {check["check"]: check for check in checks}

    assert results["ratings.invalid_values"]["observed"] == 1


def test_duplicate_interaction(connection):
    connection.execute("""
        INSERT INTO ratings VALUES
            (1, 10, 4.5, 1600000000)
    """)

    config = load_config()
    config["validation"]["expected_unique_users"] = 2

    checks = validate_ratings(connection, config)

    results = {check["check"]: check for check in checks}

    assert results["ratings.duplicate_interactions"]["observed"] == 1


def test_invalid_timestamp(connection):
    connection.execute("""
        INSERT INTO ratings VALUES
            (3, 10, 4.0, -1)
    """)

    config = load_config()
    config["validation"]["expected_unique_users"] = 3

    checks = validate_ratings(connection, config)

    results = {check["check"]: check for check in checks}

    assert results["ratings.invalid_timestamps"]["observed"] == 1


def test_count_query(connection):
    result = count_query(
        connection,
        "ratings.count",
        "SELECT COUNT(*) FROM ratings",
        expected=3,
    )

    assert result["passed"] is True


def test_summary_success():
    checks = [
        make_check("first", 0),
        make_check("second", 0),
    ]

    summary = summarize_checks(checks)

    assert summary["status"] == "passed"
    assert summary["passed_checks"] == 2


def test_summary_with_warning():
    checks = [
        make_check("first", 0),
        make_check("second", 1, severity="warning"),
    ]

    summary = summarize_checks(checks)

    assert summary["status"] == "passed"
    assert summary["warnings"] == 1
    assert summary["critical_errors"] == 0


def test_summary_with_error():
    checks = [
        make_check("first", 0),
        make_check("second", 1),
    ]

    summary = summarize_checks(checks)

    assert summary["status"] == "failed"
    assert summary["critical_errors"] == 1
