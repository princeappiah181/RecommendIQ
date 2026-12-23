"""Build and validate unified point-in-time model-ready feature datasets."""

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from src.data.ingest import create_connection, sql_literal
from src.features.affinity import (
    build_affinity_features,
    build_evaluation_genre_history,
    build_frozen_genre_snapshot,
    build_movie_genre_bridge,
    validate_affinity_config,
)
from src.features.content import attach_content_features, build_movie_content
from src.features.history import (
    INTERACTION_COLUMNS,
    build_evaluation_history,
    build_frozen_snapshots,
    load_feature_config,
)
from src.features.optimized_affinity import materialize_training_affinity
from src.features.optimized_history import (
    materialize_training_history,
    register_materialized_history,
)
from src.features.resources import (
    configure_feature_connection,
    ensure_disk_capacity,
    peak_memory_mib,
)
from src.features.validate import (
    OUTPUT_COLUMNS,
    PARTITIONS,
    quote_identifier,
    validate_feature_partition,
    validate_split_boundaries,
)
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)


def register_parquet_relation(connection, relation: str, files: list[Path]) -> None:
    """Register only the explicitly enumerated immutable Parquet files."""
    if not files or any(not Path(file).is_file() for file in files):
        raise FileNotFoundError(f"Missing Parquet files for {relation}.")
    paths = ", ".join(sql_literal(str(file)) for file in files)
    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW {quote_identifier(relation)} AS
        SELECT * FROM read_parquet([{paths}], hive_partitioning = false)
    """)


def register_inputs(connection, split_directory, movies_path, sample_percentage):
    """Sample the same deterministic user population across every time split."""
    if type(sample_percentage) is not int or not 1 <= sample_percentage <= 100:
        raise ValueError("Sample percentage must be an integer from 1 to 100.")
    projection = ", ".join(quote_identifier(col) for col in INTERACTION_COLUMNS)
    for partition in PARTITIONS:
        path = Path(split_directory) / f"{partition}.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
        connection.execute(f"""
            CREATE OR REPLACE TEMP VIEW {partition}_split AS
            SELECT {projection}
            FROM read_parquet({sql_literal(str(path))})
            WHERE HASH(userId) % 100 < {sample_percentage}
        """)
    register_parquet_relation(connection, "movies", [Path(movies_path)])


def export_relation(
    connection, relation, destination, expected_rows, compression, reserve
):
    """Materialize a relation once and verify exported row count before renaming."""
    if compression not in {"zstd", "snappy", "uncompressed"}:
        raise ValueError("Unsupported compression format.")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    ensure_disk_capacity(destination.parent, reserve)
    temporary = destination.with_suffix(".tmp.parquet")
    started = perf_counter()
    try:
        connection.execute(f"""
            COPY (SELECT * FROM {quote_identifier(relation)})
            TO {sql_literal(str(temporary))}
            (FORMAT PARQUET, COMPRESSION {compression})
        """)
        count = connection.execute(
            "SELECT COUNT(*) FROM read_parquet(?)", [str(temporary)]
        ).fetchone()[0]
        if count != expected_rows:
            raise RuntimeError(f"{relation}: exported row count mismatch.")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "rows": int(count),
        "size_bytes": destination.stat().st_size,
        "elapsed_seconds": round(perf_counter() - started, 4),
    }


def build_feature_partitions(
    connection,
    config: dict[str, Any],
    output_directory: Path,
    working_directory: Path,
    *,
    validation_buckets: int,
) -> dict[str, Any]:
    """Generate all partitions using pre-registered splits and movie metadata.

    Both destinations must be fresh. The caller is responsible for publishing
    the output only after the entire build and validation have succeeded.
    """
    started = perf_counter()
    output_directory = Path(output_directory)
    working_directory = Path(working_directory)
    for directory in (output_directory, working_directory):
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise ValueError(f"Build directory must be empty: {directory}")
    if output_directory.resolve() == working_directory.resolve():
        raise ValueError("Output and working directories must be distinct.")

    history = config["history"]
    content = config["content"]
    affinity = config["genre_affinity"]
    optimization = config["optimization"]
    options = optimization["affinity"]
    compression = optimization["storage"]["compression"].lower()
    reserve = float(optimization["resources"]["minimum_free_disk_gib"])

    if not optimization["enabled"]:
        raise ValueError("The unified scalable pipeline requires optimization.enabled.")
    if not history["enabled"]:
        raise ValueError("Historical features must be enabled.")
    validate_affinity_config(affinity)
    for name in ("partition_content", "single_validation"):
        if type(options[name]) is not bool:
            raise TypeError(f"optimization.affinity.{name} must be boolean.")

    splits = validate_split_boundaries(connection)
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "split_summary": splits,
        "partition_reports": {},
        "execution": {
            "history": "bucketed_point_in_time",
            "evaluation": "frozen_training",
            "batching": dict(optimization["batching"]),
            "affinity": dict(options),
            "resources": dict(optimization["resources"]),
            "validation_buckets": validation_buckets,
            "compression": compression,
        },
        "historical_intermediates": {},
    }

    LOGGER.info("Building training historical intermediates.")
    history_directory = working_directory / "history"
    records = materialize_training_history(
        connection, history, optimization, history_directory
    )
    report["historical_intermediates"] = {
        "files": len(records),
        "size_bytes": sum(record["size_bytes"] for record in records),
    }
    register_materialized_history(connection, history, history_directory)

    # Materialize the reconstructed history once rather than repeatedly
    # evaluating the multi-way join while attaching content features.
    train_history_path = working_directory / "train_history.parquet"
    export_relation(
        connection,
        "optimized_train_history_features",
        train_history_path,
        splits["train"]["rows"],
        compression,
        reserve,
    )
    register_parquet_relation(
        connection, "train_history_features", [train_history_path]
    )

    LOGGER.info("Building movie content and genre bridge.")
    build_movie_content(connection, content)
    build_movie_genre_bridge(connection)
    attach_content_features(connection, "train", content)
    shared_content = working_directory / "train_content.parquet"
    export_relation(
        connection,
        "train_content_features",
        shared_content,
        splits["train"]["rows"],
        compression,
        reserve,
    )
    register_parquet_relation(connection, "train_content_features", [shared_content])

    LOGGER.info("Materializing training affinity features.")
    inventory = materialize_training_affinity(
        connection,
        affinity,
        optimization,
        output_directory / "train",
        partition_content=options["partition_content"],
        single_validation=options["single_validation"],
    )
    train_files = [Path(record["file"]) for record in inventory["files"]]
    register_parquet_relation(connection, "train_affinity_features", train_files)
    LOGGER.info("Validating training output.")
    training_report = validate_feature_partition(
        connection,
        "train",
        "train_affinity_features",
        validation_buckets=validation_buckets,
    )
    train_schema = training_report["schema"]
    training_report.update(
        {
            "files": [str(file.relative_to(output_directory)) for file in train_files],
            "size_bytes": inventory["size_bytes"],
            "affinity_materialization_seconds": inventory["elapsed_seconds"],
            "content_partition_seconds": inventory["content_partition_seconds"],
        }
    )
    report["partition_reports"]["train"] = training_report

    LOGGER.info("Creating frozen training snapshots for evaluation.")
    build_frozen_snapshots(connection, history)
    build_frozen_genre_snapshot(connection, affinity)

    for partition in ("validation", "test"):
        LOGGER.info("Generating and validating %s features.", partition)
        stage_started = perf_counter()
        build_evaluation_history(connection, partition, history)
        attach_content_features(connection, partition, content)
        # Freeze the context once; the affinity view accesses it twice.
        context_path = working_directory / f"{partition}_content.parquet"
        export_relation(
            connection,
            f"{partition}_content_features",
            context_path,
            splits[partition]["rows"],
            compression,
            reserve,
        )
        register_parquet_relation(
            connection, f"{partition}_content_features", [context_path]
        )
        build_evaluation_genre_history(connection, partition)
        build_affinity_features(connection, partition, affinity)
        path = output_directory / partition / "part_0000.parquet"
        stats = export_relation(
            connection,
            f"{partition}_affinity_features",
            path,
            splits[partition]["rows"],
            compression,
            reserve,
        )
        relation = f"{partition}_published_features"
        register_parquet_relation(connection, relation, [path])
        validated = validate_feature_partition(
            connection,
            partition,
            relation,
            validation_buckets=validation_buckets,
        )
        if validated["schema"] != train_schema:
            raise RuntimeError(f"{partition}: feature schema differs from training.")
        validated.update(
            {
                "files": [str(path.relative_to(output_directory))],
                "size_bytes": stats["size_bytes"],
                "stage_seconds": round(perf_counter() - stage_started, 4),
            }
        )
        report["partition_reports"][partition] = validated

    report.update(
        {
            "status": "passed",
            "total_rows": sum(
                item["rows"] for item in report["partition_reports"].values()
            ),
            "feature_columns": list(OUTPUT_COLUMNS[len(INTERACTION_COLUMNS) :]),
            "total_columns": len(OUTPUT_COLUMNS),
            "elapsed_seconds": round(perf_counter() - started, 4),
            "process_peak_memory_mib": round(peak_memory_mib(), 4),
            "memory_scope": "Cumulative process high-water mark, not isolated stage RSS.",
        }
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-percentage", type=int, default=1)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--user-buckets", type=int, default=None)
    parser.add_argument("--movie-buckets", type=int, default=None)
    parser.add_argument("--affinity-user-buckets", type=int, default=None)
    parser.add_argument("--validation-buckets", type=int, default=None)
    parser.add_argument(
        "--partition-content", action=argparse.BooleanOptionalAction, default=None
    )
    args = parser.parse_args()
    if not 1 <= args.sample_percentage <= 100:
        parser.error("--sample-percentage must be between 1 and 100.")
    run_name = args.run_name or (
        "full"
        if args.sample_percentage == 100
        else f"sample_{args.sample_percentage:03d}pct"
    )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_name):
        parser.error("Invalid run name. Use letters, digits, underscore or hyphen.")

    config = load_feature_config()
    optimization = config["optimization"]
    for name, value in (
        ("user_buckets", args.user_buckets),
        ("movie_buckets", args.movie_buckets),
        ("affinity_user_buckets", args.affinity_user_buckets),
    ):
        if value is not None:
            if value < 1:
                parser.error(f"{name} must be positive.")
            optimization["batching"][name] = value
    if args.partition_content is not None:
        optimization["affinity"]["partition_content"] = args.partition_content
    validation_buckets = args.validation_buckets
    if validation_buckets is None:
        validation_buckets = (
            4
            if args.sample_percentage <= 10
            else optimization["batching"]["affinity_user_buckets"]
        )
    if validation_buckets < 1:
        parser.error("--validation-buckets must be positive.")

    output_root = resolve_path(config["paths"]["output_directory"]) / "runs"
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / run_name
    if destination.exists():
        raise FileExistsError(
            f"Run already exists: {destination}. Choose another --run-name."
        )
    intermediate_root = resolve_path(optimization["storage"]["intermediate_directory"])
    intermediate_root.mkdir(parents=True, exist_ok=True)
    reserve = float(optimization["resources"]["minimum_free_disk_gib"])
    ensure_disk_capacity(output_root, reserve)
    ensure_disk_capacity(intermediate_root, reserve)

    # Publish only after validation of all partitions, on the same filesystem.
    with TemporaryDirectory(prefix=".feature_build_", dir=output_root) as staging:
        pending = Path(staging) / "output"
        with (
            TemporaryDirectory(prefix="feature_work_", dir=intermediate_root) as work,
            create_connection(load_config()) as connection,
        ):
            configure_feature_connection(connection, optimization)
            register_inputs(
                connection,
                resolve_path(config["paths"]["split_directory"]),
                resolve_path("data/processed/movielens/movies.parquet"),
                args.sample_percentage,
            )
            report = build_feature_partitions(
                connection,
                config,
                pending,
                Path(work),
                validation_buckets=validation_buckets,
            )
        report.update(
            {
                "run_name": run_name,
                "sample_percentage": args.sample_percentage,
                "sampling_method": "HASH(userId) % 100 < sample_percentage, across all splits",
                "feature_version": config["version"],
                "feature_config": config,
                "output_directory": str(destination),
            }
        )
        (pending / "manifest.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if destination.exists():
            raise FileExistsError(f"Run already exists: {destination}")
        pending.rename(destination)
    LOGGER.info("Published validated feature run: %s", destination)
    print(
        json.dumps(
            {
                "status": report["status"],
                "sample_percentage": args.sample_percentage,
                "rows": {
                    p: item["rows"] for p, item in report["partition_reports"].items()
                },
                "engineered_features": len(report["feature_columns"]),
                "total_columns": report["total_columns"],
                "elapsed_seconds": report["elapsed_seconds"],
                "process_peak_memory_mib": report["process_peak_memory_mib"],
                "manifest": str(destination / "manifest.json"),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
