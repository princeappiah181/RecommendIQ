"""Memory-aware supervised arrays from the audited model feature contract."""

import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from src.models.baselines import matching_audit
from src.models.dataset import (
    FEATURE_COLUMNS,
    TASK_TARGETS,
    load_feature_manifest,
    quote_identifier,
    register_sample,
    register_source,
    validate_sampling,
)
from src.utils.config import resolve_path


def matrix_size_mib(rows: int) -> float:
    """Estimate the float32 matrix plus a single float32 target vector."""
    return rows * (len(FEATURE_COLUMNS) + 1) * 4 / 1024**2


def supervised_sql(view: str, task: str) -> str:
    """Project only predictors and one label, in a deterministic row order."""
    if task not in TASK_TARGETS:
        raise ValueError(f"Unknown supervised task: {task}")
    columns = FEATURE_COLUMNS + (TASK_TARGETS[task],)
    projection = ", ".join(
        f"CAST({quote_identifier(name)} AS FLOAT) AS {quote_identifier(name)}"
        for name in columns
    )
    return (
        f"SELECT {projection} FROM {quote_identifier(view)} "
        "ORDER BY userId, movieId, timestamp"
    )


def _numeric_column(values: Any, rows: int, name: str) -> np.ndarray:
    if np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)):
        raise ValueError(f"Masked values in {name}.")
    vector = np.asarray(values, dtype=np.float32)
    if vector.shape != (rows,) or not np.isfinite(vector).all():
        raise ValueError(f"Invalid numeric values or row count for {name}.")
    return vector


def load_matrix(
    connection: duckdb.DuckDBPyConnection,
    view: str,
    task: str,
    expected_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create one float32 matrix and a separately aligned label vector."""
    if expected_rows < 1:
        raise ValueError("Cannot materialize an empty modeling sample.")
    if task not in TASK_TARGETS:
        raise ValueError(f"Unknown supervised task: {task}")
    target = TASK_TARGETS[task]
    count = connection.execute(
        f"SELECT COUNT(*) FROM {quote_identifier(view)}"
    ).fetchone()[0]
    if count != expected_rows:
        raise ValueError("Sample row count differs from the dataset audit.")
    values = connection.execute(supervised_sql(view, task)).fetchnumpy()
    matrix = np.empty((expected_rows, len(FEATURE_COLUMNS)), dtype=np.float32)
    for index, name in enumerate(FEATURE_COLUMNS):
        matrix[:, index] = _numeric_column(values.pop(name), expected_rows, name)
    y = _numeric_column(values.pop(target), expected_rows, target)
    if task == "regression" and (
        np.any((y < 0.5) | (y > 5.0)) or np.any(y * 2 != np.floor(y * 2))
    ):
        raise ValueError("Invalid rating target.")
    if task == "classification" and not np.isin(y, (0, 1)).all():
        raise ValueError("Invalid binary classification target.")
    if task == "ranking" and not np.isin(y, (0, 1, 2, 3)).all():
        raise ValueError("Invalid graded relevance target.")
    return matrix, y


def load_supervised_samples(
    config: dict[str, Any],
    percentage: int,
    task: str,
    matrix_budget_mib: float,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Load train/validation only after verifying their matching audit.

    The budget limits the final matrix size, not total process RSS. Conversion,
    fitting and evaluation require additional memory.
    """
    if task not in TASK_TARGETS:
        raise ValueError(f"Unknown supervised task: {task}")
    seed = config["sampling"]["seed"]
    validate_sampling(percentage, seed)
    if not np.isfinite(matrix_budget_mib) or matrix_budget_mib <= 0:
        raise ValueError("Matrix memory budget must be positive and finite.")
    root = resolve_path(config["dataset"]["run_directory"])
    manifest = load_feature_manifest(root, config["dataset"]["expected_rows"])
    manifest_hash = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    audit_path, audit = matching_audit(
        resolve_path(config["reports"]["directory"]), percentage, seed, manifest_hash
    )

    expected = {}
    for split in ("train", "validation"):
        report = audit["partitions"][split]
        if (
            report["sample_rows"] < 1
            or report["invalid_feature_rows"]
            or report["invalid_target_or_metadata_rows"]
        ):
            raise ValueError(f"{split}: a clean, nonempty audited sample is required.")
        expected[split] = report["sample_rows"]
    estimated = sum(matrix_size_mib(count) for count in expected.values())
    if estimated > matrix_budget_mib:
        raise ValueError(
            f"Estimated matrix size {estimated:.1f} MiB exceeds "
            f"the {matrix_budget_mib:.1f} MiB budget; use a smaller sample."
        )

    arrays = {}
    with duckdb.connect(
        config={
            "threads": config["resources"]["threads"],
            "memory_limit": config["resources"]["memory_limit"],
        }
    ) as connection:
        for split in ("train", "validation"):
            register_source(connection, root, manifest, split)
            view = register_sample(connection, split, percentage, seed)
            arrays[split] = load_matrix(connection, view, task, expected[split])

    metadata = {
        "task": task,
        "sample_percentage": percentage,
        "seed": seed,
        "train_rows": expected["train"],
        "validation_rows": expected["validation"],
        "train_users": audit["partitions"]["train"]["sample_users"],
        "validation_users": audit["partitions"]["validation"]["sample_users"],
        "feature_manifest_sha256": manifest_hash,
        "dataset_audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        "matrix_dtype": "float32",
        "matrix_size_mib": round(estimated, 4),
    }
    return arrays, metadata


def verify_baseline_report(path: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Require exactly the same audited validation sample for comparisons."""
    baseline = json.loads(path.read_text(encoding="utf-8"))
    keys = (
        "sample_percentage",
        "seed",
        "validation_rows",
        "feature_manifest_sha256",
        "dataset_audit_sha256",
    )
    if (
        baseline.get("status") != "passed"
        or baseline.get("evaluation_partition") != "validation"
        or baseline.get("test_evaluated") is not False
        or any(baseline.get(key) != metadata[key] for key in keys)
    ):
        raise ValueError("Baseline report does not match the audited model sample.")
    return baseline
