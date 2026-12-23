"""Audit the full feature run and prepare a reproducible modeling sample."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any

import duckdb

from src.models.dataset import (
    CONTRACT_VERSION,
    DATASET_SCHEMA,
    FEATURE_COLUMNS,
    FEATURE_GROUPS,
    PARTITIONS,
    load_feature_manifest,
    load_model_config,
    quote_identifier,
    register_sample,
    register_source,
    validate_sampling,
)
from src.utils.config import resolve_path


def summarize_sample(
    connection: duckdb.DuckDBPyConnection, view: str
) -> dict[str, Any]:
    """Audit sample predictors and targets without loading a NumPy matrix."""
    columns = [quote_identifier(name) for name in FEATURE_COLUMNS]
    invalid_features = " OR ".join(
        f"({name} IS NULL OR NOT isfinite(CAST({name} AS DOUBLE)))" for name in columns
    )
    row = connection.execute(f"""
        SELECT COUNT(*), COUNT(DISTINCT userId), MIN(timestamp), MAX(timestamp),
            COUNT(*) FILTER (WHERE {invalid_features}),
            COUNT(*) FILTER (
                WHERE userId IS NULL OR movieId IS NULL OR timestamp IS NULL
                OR rating IS NULL OR NOT isfinite(CAST(rating AS DOUBLE))
                OR rating < 0.5 OR rating > 5.0 OR rating * 2 != FLOOR(rating * 2)
                OR liked IS NULL OR liked != CAST(rating >= 4.0 AS UTINYINT)
                OR relevance IS NULL
            )
        FROM {quote_identifier(view)}
    """).fetchone()
    count, users, first, last, invalid, invalid_targets = row
    if count == 0 or invalid or invalid_targets:
        raise ValueError(
            f"{view}: rows={count}, invalid predictors={invalid}, "
            f"invalid metadata or targets={invalid_targets}."
        )
    distributions = {}
    for target in ("rating", "liked", "relevance"):
        distributions[target] = {
            str(value): n
            for value, n in connection.execute(
                f"SELECT {target}, COUNT(*) FROM {quote_identifier(view)} "
                f"GROUP BY {target} ORDER BY {target}"
            ).fetchall()
        }
    return {
        "sample_rows": count,
        "sample_users": users,
        "first_timestamp": first,
        "last_timestamp": last,
        "invalid_feature_rows": invalid,
        "invalid_target_or_metadata_rows": invalid_targets,
        "target_distributions": distributions,
    }


def audit_dataset(config: dict[str, Any], percentage: int) -> dict[str, Any]:
    """Audit train/validation samples and inspect only test metadata."""
    started = perf_counter()
    root = resolve_path(config["dataset"]["run_directory"])
    expected = config["dataset"]["expected_rows"]
    seed = config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    manifest = load_feature_manifest(root, expected)
    partitions = {}
    with duckdb.connect(
        config={
            "threads": config["resources"]["threads"],
            "memory_limit": config["resources"]["memory_limit"],
        }
    ) as connection:
        for split in PARTITIONS:
            source = register_source(connection, root, manifest, split)
            if split == "test":
                partitions[split] = {
                    "manifest_rows": expected[split],
                    "schema_and_inventory": "passed",
                    "sample_status": "reserved_for_final_evaluation",
                }
                continue
            actual = connection.execute(
                f"SELECT COUNT(*) FROM {quote_identifier(source)}"
            ).fetchone()[0]
            if actual != expected[split]:
                raise ValueError(f"{split}: unexpected full partition row count.")
            view = register_sample(connection, split, percentage, seed)
            partitions[split] = {
                "full_rows": actual,
                **summarize_sample(connection, view),
            }

    if (
        partitions["train"]["last_timestamp"]
        >= partitions["validation"]["first_timestamp"]
    ):
        raise ValueError("Sampled train and validation timestamps overlap.")
    return {
        "status": "passed",
        "contract_version": CONTRACT_VERSION,
        "feature_run": config["dataset"]["run_directory"],
        "feature_manifest_sha256": hashlib.sha256(
            (root / "manifest.json").read_bytes()
        ).hexdigest(),
        "duckdb_version": duckdb.__version__,
        "sample_percentage": percentage,
        "seed": seed,
        "sampling_method": "HASH(CAST(userId AS BIGINT) + seed) % 100 < percentage",
        "predictor_count": len(FEATURE_COLUMNS),
        "total_columns": len(DATASET_SCHEMA),
        "feature_groups": FEATURE_GROUPS,
        "partitions": partitions,
        "elapsed_seconds": round(perf_counter() - started, 4),
    }


def write_report(report: dict[str, Any], path: Path) -> None:
    """Write a JSON audit atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temp_path = Path(file.name)
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--sample-percentage", type=int)
    args = parser.parse_args()
    config = load_model_config(args.config)
    percentage = (
        config["sampling"]["default_percentage"]
        if args.sample_percentage is None
        else args.sample_percentage
    )
    report = audit_dataset(config, percentage)
    output = (
        resolve_path(config["reports"]["directory"])
        / f"dataset_audit_{percentage:03d}pct.json"
    )
    write_report(report, output)
    print(
        json.dumps(
            {
                "status": report["status"],
                "sample_percentage": percentage,
                "predictor_count": report["predictor_count"],
                "partitions": report["partitions"],
                "elapsed_seconds": report["elapsed_seconds"],
                "report": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
