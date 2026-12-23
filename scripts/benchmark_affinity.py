"""Benchmark batched training affinity against its unbatched reference.

Both implementations receive the same user-preserving training sample,
precomputed historical/content features and movie-genre bridge. Timed
stages include Parquet export; the optimized stage also includes its
production batch checks. Equivalence validation is outside both timers.
"""

import argparse
import json
import math
import platform
import tempfile
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import duckdb

from src.data.ingest import create_connection, sql_literal
from src.features.affinity import (
    AFFINITY_FEATURES,
    build_affinity_features,
    build_movie_genre_bridge,
    build_training_genre_history,
)
from src.features.content import (
    CONTENT_FEATURES,
    attach_content_features,
    build_movie_content,
)
from src.features.history import (
    HISTORICAL_FEATURES,
    INTERACTION_COLUMNS,
    build_training_history,
    load_feature_config,
)
from src.features.optimized_affinity import (
    materialize_training_affinity,
    validate_bucket,
)
from src.features.resources import (
    configure_feature_connection,
    ensure_disk_capacity,
    peak_memory_mib,
)
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)
KEYS = "userId, movieId, timestamp"
EXACT_FEATURES = {
    "affinity_genre_count",
    "affinity_seen_genre_count",
    "affinity_unseen_genre_count",
    "affinity_support_sum",
    "affinity_support_max",
    "affinity_is_cold",
}
RELATIONS = {
    "input": "train_content_features",
    "reference": "reference_affinity",
    "optimized": "optimized_affinity",
}


def quote_identifier(name):
    """Quote a column identifier from a DESCRIBE result."""
    return '"' + name.replace('"', '""') + '"'


def schema(connection, relation):
    return [
        (row[0], row[1])
        for row in connection.execute(f"DESCRIBE {relation}").fetchall()
    ]


def register_parquet(connection, relation, paths):
    """Register only the explicitly enumerated output files."""
    if not paths:
        raise ValueError("No Parquet files supplied.")
    literals = ", ".join(sql_literal(str(path)) for path in paths)
    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW {relation} AS
        SELECT * FROM read_parquet([{literals}])
    """)


def export_parquet(connection, relation, destination, compression):
    compression = compression.lower()
    if compression not in {"zstd", "snappy", "uncompressed"}:
        raise ValueError("Unsupported compression.")
    connection.execute(f"""
        COPY (SELECT * FROM {relation})
        TO {sql_literal(str(destination))}
        (FORMAT PARQUET, COMPRESSION {compression})
    """)


def count_rows(connection, relation):
    return connection.execute(f"SELECT COUNT(*) FROM {relation}").fetchone()[0]


def assert_unique_keys(connection, relation):
    bad = connection.execute(f"""
        SELECT COUNT(*) FROM (
            SELECT {KEYS}
            FROM {relation}
            GROUP BY {KEYS}
            HAVING COUNT(*) > 1 OR userId IS NULL
                OR movieId IS NULL OR timestamp IS NULL
        )
    """).fetchone()[0]
    if bad:
        raise RuntimeError(f"{relation}: duplicate or null interaction keys.")


def assert_same_keys(connection, expected, observed):
    if count_rows(connection, expected) != count_rows(connection, observed):
        raise RuntimeError(f"{observed}: row count differs from {expected}.")
    missing = connection.execute(f"""
        SELECT COUNT(*) FROM {expected}
        ANTI JOIN {observed} USING ({KEYS})
    """).fetchone()[0]
    if missing:
        raise RuntimeError(f"{observed}: missing interaction keys.")


def changed_original_rows(connection, expected, observed, columns):
    conditions = " OR ".join(
        f"e.{quote_identifier(col)} IS DISTINCT FROM o.{quote_identifier(col)}"
        for col in columns
    )
    return connection.execute(f"""
        SELECT COUNT(*) FROM {expected} e
        JOIN {observed} o USING ({KEYS})
        WHERE {conditions}
    """).fetchone()[0]


def feature_expressions(relative_tolerance, absolute_tolerance):
    expressions = []
    for feature in AFFINITY_FEATURES:
        name = quote_identifier(feature)
        r = f"CAST(r.{name} AS DOUBLE)"
        o = f"CAST(o.{name} AS DOUBLE)"
        finite = f"(ISFINITE({r}) AND ISFINITE({o}))"
        difference = f"ABS({r} - {o})"
        if feature in EXACT_FEATURES:
            outside = f"r.{name} IS DISTINCT FROM o.{name}"
        else:
            tolerance = f"({absolute_tolerance} + {relative_tolerance} * ABS({r}))"
            outside = f"{difference} > {tolerance}"
        expressions.extend(
            [
                f"COUNT(*) FILTER (WHERE NOT COALESCE({finite}, FALSE) OR {outside})",
                f"MAX(CASE WHEN {finite} THEN {difference} END)",
            ]
        )
    return ", ".join(expressions)


def compare_affinity_features(
    connection, user_buckets, relative_tolerance=1e-8, absolute_tolerance=1e-8
):
    """Compare all output features and preserved context, one user bucket at a time.

    Structural failures raise immediately. Numerical failures and changed
    original values are returned in the report. Both NaN and NULL fail.
    """
    validate_bucket(0, user_buckets)
    for value in (relative_tolerance, absolute_tolerance):
        if not math.isfinite(value) or value < 0:
            raise ValueError("Tolerances must be finite and nonnegative.")

    source_schema = schema(connection, RELATIONS["input"])
    reference_schema = schema(connection, RELATIONS["reference"])
    optimized_schema = schema(connection, RELATIONS["optimized"])
    original = [name for name, _ in source_schema]
    expected_names = tuple(original) + AFFINITY_FEATURES
    if tuple(name for name, _ in reference_schema) != expected_names:
        raise RuntimeError("Reference feature schema differs from expected schema.")
    if reference_schema != optimized_schema:
        raise RuntimeError("Reference and optimized feature schemas differ.")
    if reference_schema[: len(source_schema)] != source_schema:
        raise RuntimeError("Original content column types changed.")

    total_rows = count_rows(connection, RELATIONS["input"])
    if total_rows == 0:
        raise RuntimeError("Cannot compare an empty benchmark.")
    for relation in (RELATIONS["reference"], RELATIONS["optimized"]):
        if count_rows(connection, relation) != total_rows:
            raise RuntimeError(f"{relation}: row count differs from input.")

    features = [
        {
            "feature": feature,
            "mismatches": 0,
            "max_absolute_difference": 0.0,
            "comparison": "exact" if feature in EXACT_FEATURES else "tolerance",
        }
        for feature in AFFINITY_FEATURES
    ]
    original_mismatches = {"reference": 0, "optimized": 0}
    expressions = feature_expressions(relative_tolerance, absolute_tolerance)
    compared = 0
    for bucket in range(user_buckets):
        try:
            for suffix, relation in RELATIONS.items():
                table = f"affinity_compare_{suffix}"
                connection.execute(f"""
                    CREATE TEMP TABLE {table} AS
                    SELECT * FROM {relation}
                    WHERE HASH(userId) % {user_buckets} = {bucket}
                """)
                assert_unique_keys(connection, table)

            for suffix in ("reference", "optimized"):
                observed = f"affinity_compare_{suffix}"
                assert_same_keys(connection, "affinity_compare_input", observed)
                original_mismatches[suffix] += changed_original_rows(
                    connection, "affinity_compare_input", observed, original
                )

            compared += count_rows(connection, "affinity_compare_input")
            values = connection.execute(f"""
                SELECT {expressions}
                FROM affinity_compare_reference r
                JOIN affinity_compare_optimized o USING ({KEYS})
            """).fetchone()
            for index, feature in enumerate(features):
                mismatches = values[2 * index]
                maximum = values[2 * index + 1]
                feature["mismatches"] += mismatches
                if maximum is not None:
                    if not math.isfinite(maximum):
                        raise RuntimeError("Non-finite absolute difference.")
                    feature["max_absolute_difference"] = max(
                        feature["max_absolute_difference"], maximum
                    )
        finally:
            for suffix in RELATIONS:
                connection.execute(f"DROP TABLE IF EXISTS affinity_compare_{suffix}")

    if compared != total_rows:
        raise RuntimeError("Comparison did not cover all input rows.")

    for feature in features:
        feature["passed"] = feature["mismatches"] == 0

    return {
        "reference_rows": total_rows,
        "optimized_rows": total_rows,
        "compared_rows": compared,
        "original_columns": len(original),
        "missing_keys": 0,
        "original_value_mismatches": original_mismatches,
        "relative_tolerance": relative_tolerance,
        "absolute_tolerance": absolute_tolerance,
        "features": features,
        "feature_mismatches": sum(f["mismatches"] for f in features),
        "maximum_absolute_difference": max(
            f["max_absolute_difference"] for f in features
        ),
        "passed": not any(original_mismatches.values())
        and all(f["passed"] for f in features),
    }


def prepare_shared_inputs(connection, config, sample_percentage, directory):
    """Sample complete user histories, then compute shared context once."""
    train_path = resolve_path("data/processed/splits/train.parquet")
    movies_path = resolve_path("data/processed/movielens/movies.parquet")
    connection.execute(f"""
        CREATE TEMP TABLE train_split AS
        SELECT * FROM read_parquet({sql_literal(str(train_path))})
        WHERE HASH(userId) % 100 < {sample_percentage}
    """)
    sample_rows, sample_users = connection.execute("""
        SELECT COUNT(*), COUNT(DISTINCT userId) FROM train_split
    """).fetchone()
    if not sample_rows:
        raise RuntimeError("Benchmark sample is empty.")
    register_parquet(connection, "movies", [movies_path])
    build_training_history(connection, config["history"])
    build_movie_content(connection, config["content"])
    attach_content_features(connection, "train", config["content"])
    build_movie_genre_bridge(connection)
    shared_path = directory / "shared_content.parquet"
    compression = config["optimization"]["storage"]["compression"]
    export_parquet(connection, "train_content_features", shared_path, compression)
    register_parquet(connection, "train_content_features", [shared_path])
    expected_columns = INTERACTION_COLUMNS + HISTORICAL_FEATURES + CONTENT_FEATURES
    if tuple(name for name, _ in schema(connection, "train_content_features")) != (
        expected_columns
    ):
        raise RuntimeError("Shared context schema differs from configured features.")
    assert_unique_keys(connection, "train_split")
    assert_unique_keys(connection, "train_content_features")
    assert_same_keys(connection, "train_split", "train_content_features")
    if changed_original_rows(
        connection, "train_split", "train_content_features", INTERACTION_COLUMNS
    ):
        raise RuntimeError("Original interactions changed during shared preparation.")
    return {
        "sample_rows": sample_rows,
        "sample_users": sample_users,
        "shared_context_size_mib": round(shared_path.stat().st_size / 1024**2, 4),
    }


def write_report(report, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    try:
        temporary.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def run_benchmark(
    sample_percentage,
    user_buckets,
    order="reference-first",
    *,
    materializer=None,
    comparison_buckets=None,
    report_directory=None,
):
    """Run one workload; preserve a JSON report for success or failure."""
    if type(sample_percentage) is not int or not 1 <= sample_percentage <= 10:
        raise ValueError("Sample percentage must be an integer between 1 and 10.")
    validate_bucket(0, user_buckets)
    comparison_count = (
        user_buckets if comparison_buckets is None else comparison_buckets
    )

    validate_bucket(0, comparison_count)

    selected_materializer = (
        materialize_training_affinity if materializer is None else materializer
    )

    if order not in {"reference-first", "optimized-first"}:
        raise ValueError("Invalid execution order.")
    started = perf_counter()
    destination = resolve_path(
        "reports/features/benchmarks/"
        f"affinity_{sample_percentage}pct_u{user_buckets}.json"
    )
    if report_directory is not None:
        destination = Path(report_directory) / destination.name

    report = {
        "project": "RecommendIQ",
        "created_at": datetime.now(UTC).isoformat(),
        "sample_percentage": sample_percentage,
        "user_buckets": user_buckets,
        "execution_order": order,
        "duckdb_version": duckdb.__version__,
        "python_version": platform.python_version(),
        "sampling_method": "HASH(userId) % 100 < sample_percentage",
        "timing_scope": "Affinity computation and Parquet export; shared context "
        "and final equivalence excluded. Optimized includes batch integrity checks.",
        "memory_scope": "Cumulative process high-water mark, not isolated stage RSS.",
        "status": "failed",
    }
    if comparison_buckets is not None:
        report["comparison_buckets"] = comparison_count

    if materializer is not None:
        report["implementation"] = "integrated_materializer"

    try:
        config = deepcopy(load_feature_config())
        optimization = config["optimization"]
        affinity_config = config["genre_affinity"]
        optimization["batching"]["affinity_user_buckets"] = user_buckets
        minimum = optimization["resources"]["minimum_free_disk_gib"]
        compression = optimization["storage"]["compression"]
        report["resources"] = optimization["resources"]
        report["compression"] = compression
        intermediate = resolve_path(optimization["storage"]["intermediate_directory"])
        intermediate.mkdir(parents=True, exist_ok=True)
        ensure_disk_capacity(intermediate, minimum)

        with tempfile.TemporaryDirectory(
            prefix="affinity_benchmark_", dir=intermediate
        ) as temporary:
            directory = Path(temporary)
            with create_connection(load_config()) as con:
                configure_feature_connection(con, optimization)
                LOGGER.info("Preparing shared training sample and content features.")
                stage = perf_counter()
                report.update(
                    prepare_shared_inputs(con, config, sample_percentage, directory)
                )
                report["preparation_seconds"] = round(perf_counter() - stage, 4)
                report["preparation_peak_memory_mib"] = round(peak_memory_mib(), 4)

                def reference_stage():
                    ensure_disk_capacity(directory, minimum)
                    LOGGER.info("Building and exporting reference affinity.")
                    path = directory / "reference.parquet"
                    start = perf_counter()
                    build_training_genre_history(con, affinity_config)
                    build_affinity_features(con, "train", affinity_config)
                    export_parquet(con, "train_affinity_features", path, compression)
                    report["reference_seconds"] = perf_counter() - start
                    report["reference_size_mib"] = round(
                        path.stat().st_size / 1024**2, 4
                    )
                    report["reference_peak_memory_mib"] = round(peak_memory_mib(), 4)
                    register_parquet(con, "reference_affinity", [path])

                def optimized_stage():
                    ensure_disk_capacity(directory, minimum)
                    LOGGER.info("Building and exporting optimized affinity.")
                    start = perf_counter()
                    inventory = selected_materializer(
                        con, affinity_config, optimization, directory / "optimized"
                    )
                    report["optimized_seconds"] = perf_counter() - start

                    if materializer is not None:
                        for key in (
                            "partition_content",
                            "single_validation",
                            "content_partition_seconds",
                            "content_partition_files",
                            "content_partition_size_mib",
                        ):
                            if key in inventory:
                                report[key] = inventory[key]

                        if inventory.get("partition_content"):
                            report["timing_scope"] += (
                                " Includes physical content partitioning."
                            )
                    report["optimized_peak_memory_mib"] = round(peak_memory_mib(), 4)
                    report["output_files"] = len(inventory["files"])
                    report["optimized_size_mib"] = round(
                        inventory["size_bytes"] / 1024**2, 4
                    )
                    report["batches"] = [
                        {**item, "file": Path(item["file"]).name}
                        for item in inventory["files"]
                    ]
                    register_parquet(
                        con,
                        "optimized_affinity",
                        [Path(item["file"]) for item in inventory["files"]],
                    )

                stages = (reference_stage, optimized_stage)
                if order == "optimized-first":
                    stages = stages[::-1]
                for stage_function in stages:
                    stage_function()

                LOGGER.info("Comparing affinity outputs and original features.")
                tolerance = optimization["equivalence"]
                stage = perf_counter()
                report["equivalence"] = compare_affinity_features(
                    con,
                    comparison_count,
                    float(tolerance["relative_tolerance"]),
                    float(tolerance["absolute_tolerance"]),
                )
                report["comparison_seconds"] = round(perf_counter() - stage, 4)

        reference = report["reference_seconds"]
        optimized = report["optimized_seconds"]
        report["speedup"] = round(reference / optimized, 4)
        report["runtime_reduction_pct"] = round(100 * (1 - optimized / reference), 4)
        report["optimized_rows_per_second"] = round(
            report["sample_rows"] / optimized, 2
        )
        report["reference_seconds"] = round(reference, 4)
        report["optimized_seconds"] = round(optimized, 4)
        if report["equivalence"]["passed"]:
            report["status"] = "success"
        else:
            report["error"] = "Numerical or original-value equivalence failed."
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        LOGGER.exception("Affinity benchmark failed.")
    finally:
        report["total_seconds"] = round(perf_counter() - started, 4)
        report["peak_memory_mib"] = round(peak_memory_mib(), 4)
        write_report(report, destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-percentage", type=int, default=1)
    parser.add_argument("--user-buckets", type=int, default=4)
    parser.add_argument(
        "--order",
        choices=("reference-first", "optimized-first"),
        default="reference-first",
    )
    args = parser.parse_args()
    report = run_benchmark(args.sample_percentage, args.user_buckets, args.order)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["status"] != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
