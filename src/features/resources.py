"""Resource management utilities for feature engineering."""

import resource
import shutil
import sys
from pathlib import Path
from typing import Any

import duckdb

from src.data.ingest import sql_literal
from src.utils.config import resolve_path

GIB = 1024**3


def available_disk_gib(path: str | Path) -> float:
    """Return available disk storage in GiB."""

    directory = resolve_path(path)

    return shutil.disk_usage(directory).free / GIB


def ensure_disk_capacity(
    path: str | Path,
    minimum_free_gib: float,
) -> None:
    """Reject processing when available storage is insufficient."""

    if minimum_free_gib < 0:
        raise ValueError("Minimum disk reserve must be nonnegative.")

    available = available_disk_gib(path)

    if available < minimum_free_gib:
        raise RuntimeError(
            f"Insufficient disk space: "
            f"{available:.2f} GiB available, "
            f"{minimum_free_gib:.2f} GiB required."
        )


def peak_memory_mib() -> float:
    """Return process peak resident memory in MiB on Linux and macOS."""

    usage = resource.getrusage(resource.RUSAGE_SELF)

    if sys.platform == "darwin":
        return usage.ru_maxrss / (1024**2)

    return usage.ru_maxrss / 1024


def configure_feature_connection(
    connection: duckdb.DuckDBPyConnection,
    optimization_config: dict[str, Any],
) -> None:
    """Configure resource limits for feature computation."""

    resources = optimization_config["resources"]
    storage = optimization_config["storage"]

    threads = int(resources["threads"])

    if threads < 1:
        raise ValueError("At least one processing thread is required.")

    temp_directory = resolve_path(storage["temp_directory"])

    temp_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    ensure_disk_capacity(
        temp_directory,
        float(resources["minimum_free_disk_gib"]),
    )

    memory_limit = sql_literal(resources["memory_limit"])

    spill_limit = sql_literal(resources["max_temp_directory_size"])

    temp_path = sql_literal(temp_directory.as_posix())

    connection.execute(f"SET threads = {threads}")

    connection.execute(f"SET memory_limit = {memory_limit}")

    connection.execute(f"SET temp_directory = {temp_path}")

    connection.execute(f"SET max_temp_directory_size = {spill_limit}")

    connection.execute("SET preserve_insertion_order = false")
