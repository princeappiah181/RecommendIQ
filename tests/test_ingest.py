"""Unit tests for the MovieLens ingestion pipeline."""

import duckdb
import pytest

from src.data.ingest import (
    calculate_sha256,
    convert_table,
    create_connection,
    validate_csv_header,
)
from src.data.schemas import TABLE_SCHEMAS
from src.utils.config import load_config


@pytest.fixture
def sample_ratings(tmp_path):
    """Create a small ratings dataset for testing."""
    source = tmp_path / "ratings.csv"

    source.write_text(
        "userId,movieId,rating,timestamp\n"
        "1,10,4.5,1600000000\n"
        "1,20,3.0,1600000100\n"
        "2,10,5.0,1600000200\n",
        encoding="utf-8",
    )

    return source


def test_create_connection():
    connection = create_connection(load_config())

    try:
        result = connection.execute("SELECT 1").fetchone()

        assert result[0] == 1

    finally:
        connection.close()


def test_calculate_sha256(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_bytes(b"abc")

    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

    assert calculate_sha256(path) == expected


def test_valid_header(sample_ratings):
    validate_csv_header(
        sample_ratings,
        TABLE_SCHEMAS["ratings"],
    )


def test_invalid_header(tmp_path):
    source = tmp_path / "invalid.csv"
    source.write_text("wrong,column,names\n")

    with pytest.raises(ValueError):
        validate_csv_header(
            source,
            TABLE_SCHEMAS["ratings"],
        )


def test_convert_ratings(sample_ratings, tmp_path):
    destination = tmp_path / "ratings.parquet"

    with duckdb.connect() as connection:
        result = convert_table(
            connection=connection,
            table_name="ratings",
            source=sample_ratings,
            destination=destination,
            expected_count=3,
        )

        rows = connection.execute(
            """
            SELECT *
            FROM read_parquet(?)
            ORDER BY userId, movieId
            """,
            [str(destination)],
        ).fetchall()

    assert destination.exists()
    assert result["row_count"] == 3
    assert len(rows) == 3
    assert rows[0] == (1, 10, 4.5, 1600000000)
    assert len(result["output_sha256"]) == 64


def test_missing_source(tmp_path):
    with duckdb.connect() as connection, pytest.raises(FileNotFoundError):
        convert_table(
            connection=connection,
            table_name="ratings",
            source=tmp_path / "missing.csv",
            destination=tmp_path / "ratings.parquet",
        )


def test_incorrect_row_count(sample_ratings, tmp_path):
    destination = tmp_path / "ratings.parquet"

    with duckdb.connect() as connection, pytest.raises(ValueError):
        convert_table(
            connection=connection,
            table_name="ratings",
            source=sample_ratings,
            destination=destination,
            expected_count=100,
        )

    assert not destination.exists()
    assert not destination.with_suffix(".tmp.parquet").exists()


def test_unknown_table(sample_ratings, tmp_path):
    with duckdb.connect() as connection, pytest.raises(ValueError):
        convert_table(
            connection=connection,
            table_name="unknown",
            source=sample_ratings,
            destination=tmp_path / "unknown.parquet",
        )


def test_invalid_data_type(tmp_path):
    source = tmp_path / "ratings.csv"

    source.write_text(
        "userId,movieId,rating,timestamp\ninvalid,10,4.5,1600000000\n",
        encoding="utf-8",
    )

    destination = tmp_path / "ratings.parquet"

    with duckdb.connect() as connection, pytest.raises(duckdb.Error):
        convert_table(
            connection=connection,
            table_name="ratings",
            source=source,
            destination=destination,
        )

    assert not destination.exists()
