"""Versioned model input contract and out-of-core dataset access."""

import json
from pathlib import Path
from typing import Any

import duckdb
import yaml

from src.utils.config import resolve_path

CONTRACT_VERSION = "1.0.0"
PARTITIONS = ("train", "validation", "test")
IDENTIFIER_COLUMNS = ("userId", "movieId")
TIME_COLUMN = "timestamp"
TARGET_COLUMNS = ("rating", "liked", "relevance")
TASK_TARGETS = {
    "regression": "rating",
    "classification": "liked",
    "ranking": "relevance",
}

INTERACTION_SCHEMA = (
    ("userId", "INTEGER"),
    ("movieId", "INTEGER"),
    ("rating", "FLOAT"),
    ("timestamp", "BIGINT"),
    ("liked", "UTINYINT"),
    ("relevance", "UTINYINT"),
)

_ENTITY_SCHEMA = (
    ("rating_count", "BIGINT"),
    ("mean_rating", "DOUBLE"),
    ("rating_std", "DOUBLE"),
    ("min_rating", "DOUBLE"),
    ("max_rating", "DOUBLE"),
    ("positive_ratio", "DOUBLE"),
    ("days_since_last_rating", "DOUBLE"),
    ("history_days", "DOUBLE"),
    ("is_cold", "UTINYINT"),
)

HISTORY_SCHEMA = tuple(
    (f"{entity}_{name}", dtype)
    for entity in ("user", "movie")
    for name, dtype in _ENTITY_SCHEMA
) + (
    ("global_rating_count", "BIGINT"),
    ("global_mean_rating", "DOUBLE"),
    ("global_positive_ratio", "DOUBLE"),
)

_GENRES = (
    "action",
    "adventure",
    "animation",
    "children",
    "comedy",
    "crime",
    "documentary",
    "drama",
    "fantasy",
    "film_noir",
    "horror",
    "imax",
    "musical",
    "mystery",
    "romance",
    "sci_fi",
    "thriller",
    "war",
    "western",
)

CONTENT_SCHEMA = tuple((f"genre_{genre}", "UTINYINT") for genre in _GENRES) + (
    ("genre_count", "INTEGER"),
    ("genre_is_missing", "UTINYINT"),
    ("release_year", "INTEGER"),
    ("release_decade", "INTEGER"),
    ("release_year_is_missing", "UTINYINT"),
    ("title_char_count", "BIGINT"),
    ("title_word_count", "BIGINT"),
    ("movie_age_years", "BIGINT"),
    ("movie_release_in_future", "UTINYINT"),
)

AFFINITY_SCHEMA = (
    ("affinity_genre_count", "INTEGER"),
    ("affinity_seen_genre_count", "INTEGER"),
    ("affinity_unseen_genre_count", "INTEGER"),
    ("affinity_genre_coverage", "DOUBLE"),
    ("affinity_support_sum", "BIGINT"),
    ("affinity_support_mean", "DOUBLE"),
    ("affinity_support_max", "BIGINT"),
    ("affinity_rating_mean", "DOUBLE"),
    ("affinity_rating_min", "DOUBLE"),
    ("affinity_rating_max", "DOUBLE"),
    ("affinity_rating_std", "DOUBLE"),
    ("affinity_rating_weighted", "DOUBLE"),
    ("affinity_positive_ratio", "DOUBLE"),
    ("affinity_rating_deviation", "DOUBLE"),
    ("affinity_is_cold", "UTINYINT"),
)

FEATURE_GROUPS = {
    "historical": tuple(name for name, _ in HISTORY_SCHEMA),
    "content": tuple(name for name, _ in CONTENT_SCHEMA),
    "affinity": tuple(name for name, _ in AFFINITY_SCHEMA),
}
FEATURE_SCHEMA = HISTORY_SCHEMA + CONTENT_SCHEMA + AFFINITY_SCHEMA
FEATURE_COLUMNS = tuple(name for name, _ in FEATURE_SCHEMA)
DATASET_SCHEMA = INTERACTION_SCHEMA + FEATURE_SCHEMA


def quote_identifier(name: str) -> str:
    """Quote an SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_sampling(percentage: int, seed: int) -> None:
    """Reject invalid sample percentages and seeds."""
    if not _is_integer(percentage) or not 1 <= percentage <= 100:
        raise ValueError("Sample percentage must be an integer from 1 to 100.")
    if not _is_integer(seed) or not 0 <= seed <= 2**31 - 1:
        raise ValueError("Seed must be a nonnegative 32-bit signed integer.")


def load_model_config(path: str | Path = "configs/models.yaml") -> dict[str, Any]:
    """Load the independent model configuration."""
    with resolve_path(path).open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    if not isinstance(document, dict) or not isinstance(document.get("models"), dict):
        raise TypeError("Missing models configuration mapping.")
    config = document["models"]
    if config.get("contract_version") != CONTRACT_VERSION:
        raise ValueError("Unsupported model contract version.")
    expected = config["dataset"]["expected_rows"]
    if set(expected) != set(PARTITIONS) or any(
        not _is_integer(count) or count < 1 for count in expected.values()
    ):
        raise ValueError("Expected positive row counts for all three partitions.")
    if not config["dataset"]["run_directory"]:
        raise ValueError("Feature run directory is required.")
    validate_sampling(
        config["sampling"]["default_percentage"], config["sampling"]["seed"]
    )
    threads = config["resources"]["threads"]
    if not _is_integer(threads) or threads < 1:
        raise ValueError("At least one thread is required.")
    memory = config["resources"]["memory_limit"]
    if not isinstance(memory, str) or not memory.strip():
        raise ValueError("Memory limit must be a nonempty string.")
    if not config["reports"]["directory"]:
        raise ValueError("Report directory is required.")
    return config


def load_feature_manifest(root: Path, expected_rows: dict[str, int]) -> dict[str, Any]:
    """Require a passed full run with the versioned feature list and counts."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "passed" or manifest.get("sample_percentage") != 100:
        raise ValueError("A successfully validated 100% feature run is required.")
    if tuple(manifest["feature_columns"]) != FEATURE_COLUMNS or manifest[
        "total_columns"
    ] != len(DATASET_SCHEMA):
        raise ValueError("Manifest does not match the model feature contract.")
    counts = {
        split: manifest["partition_reports"][split]["rows"] for split in PARTITIONS
    }
    if counts != expected_rows or manifest["total_rows"] != sum(counts.values()):
        raise ValueError("Feature manifest row counts differ from the configuration.")
    return manifest


def partition_files(root: Path, manifest: dict[str, Any], split: str) -> list[Path]:
    """Compare the actual Parquet file inventory with the feature manifest."""
    if split not in PARTITIONS:
        raise ValueError(f"Unknown partition: {split}")
    files = sorted((root / split).glob("*.parquet"))
    observed = [file.relative_to(root).as_posix() for file in files]
    declared = sorted(manifest["partition_reports"][split]["files"])
    if not files or observed != declared or not all(file.is_file() for file in files):
        raise ValueError(f"{split}: Parquet inventory differs from the manifest.")
    return files


def register_source(
    connection: duckdb.DuckDBPyConnection,
    root: Path,
    manifest: dict[str, Any],
    split: str,
) -> str:
    """Register Parquet without materializing a feature matrix."""
    files = partition_files(root, manifest, split)
    view = f"model_source_{split}"
    # Validate each file's schema, not only the first file in a multi-file scan.
    for file in files:
        schema = tuple(
            (row[0], row[1])
            for row in connection.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)", [str(file)]
            ).fetchall()
        )
        if schema != DATASET_SCHEMA:
            raise ValueError(f"{split}: schema mismatch in {file.name}")
    connection.read_parquet([str(file) for file in files]).create_view(
        view, replace=True
    )
    return view


def register_sample(
    connection: duckdb.DuckDBPyConnection,
    split: str,
    percentage: int,
    seed: int,
    *,
    allow_test: bool = False,
) -> str:
    """Create a lazy, nested user sample; test access requires explicit opt-in."""
    if split not in PARTITIONS:
        raise ValueError(f"Unknown partition: {split}")
    if split == "test" and not allow_test:
        raise ValueError("Test data is reserved for final evaluation.")
    validate_sampling(percentage, seed)
    source = f"model_source_{split}"
    view = f"model_sample_{split}"
    predicate = (
        "TRUE"
        if percentage == 100
        else f"HASH(CAST(userId AS BIGINT) + {seed}) % 100 < {percentage}"
    )
    connection.execute(
        f"CREATE OR REPLACE TEMP VIEW {view} AS "
        f"SELECT * FROM {source} WHERE {predicate}"
    )
    return view


def training_columns(task: str) -> tuple[str, ...]:
    """Return predictors plus only the selected target; never other targets."""
    if task not in TASK_TARGETS:
        raise ValueError(f"Unknown modeling task: {task}")
    return FEATURE_COLUMNS + (TASK_TARGETS[task],)


def projected_training_sql(view: str, task: str) -> str:
    """Select an explicit model matrix without identifiers or other targets."""
    projection = ", ".join(quote_identifier(name) for name in training_columns(task))
    return f"SELECT {projection} FROM {quote_identifier(view)}"
