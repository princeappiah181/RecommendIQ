"""Tests for feature engineering resource management."""

import duckdb
import pytest

from src.features.resources import (
    available_disk_gib,
    configure_feature_connection,
    ensure_disk_capacity,
    peak_memory_mib,
)


@pytest.fixture
def optimization_config(tmp_path):
    return {
        "resources": {
            "threads": 2,
            "memory_limit": "1GB",
            "max_temp_directory_size": "2GiB",
            "minimum_free_disk_gib": 0.0,
        },
        "storage": {
            "temp_directory": str(tmp_path / "spill"),
        },
    }


def test_available_disk(tmp_path):
    assert available_disk_gib(tmp_path) > 0


def test_sufficient_disk(tmp_path):
    ensure_disk_capacity(tmp_path, 0.0)


def test_insufficient_disk(tmp_path):
    with pytest.raises(
        RuntimeError,
        match="Insufficient disk space",
    ):
        ensure_disk_capacity(
            tmp_path,
            1e12,
        )


def test_negative_disk_reserve(tmp_path):
    with pytest.raises(ValueError):
        ensure_disk_capacity(
            tmp_path,
            -1.0,
        )


def test_peak_memory():
    assert peak_memory_mib() > 0


def test_connection_threads(
    optimization_config,
):
    with duckdb.connect() as con:
        configure_feature_connection(
            con,
            optimization_config,
        )

        threads = con.execute("""
            SELECT current_setting('threads')
        """).fetchone()[0]

        assert threads == 2


def test_temporary_directory(
    optimization_config,
):
    with duckdb.connect() as con:
        configure_feature_connection(
            con,
            optimization_config,
        )

        directory = con.execute("""
            SELECT current_setting(
                'temp_directory'
            )
        """).fetchone()[0]

        assert directory == optimization_config["storage"]["temp_directory"]


def test_invalid_threads(
    optimization_config,
):
    optimization_config["resources"]["threads"] = 0

    with duckdb.connect() as con, pytest.raises(ValueError):
        configure_feature_connection(
            con,
            optimization_config,
        )
