"""Experimental benchmark for physically partitioned affinity inputs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import scripts.benchmark_affinity as benchmark
import src.features.optimized_affinity as optimized
from src.data.ingest import sql_literal
from src.features.resources import ensure_disk_capacity


def run_experiment(sample_percentage, user_buckets, order):
    """Benchmark partitioned inputs without modifying production code."""

    metrics = {
        "implementation": "physically_partitioned_content",
    }

    original_materializer = optimized.materialize_training_affinity
    original_writer = benchmark.write_report

    def partitioned_materializer(
        connection,
        config,
        optimization_config,
        output_directory,
    ):
        output_directory = Path(output_directory)

        n_buckets = optimization_config["batching"]["affinity_user_buckets"]
        compression = optimization_config["storage"]["compression"].lower()

        minimum = optimization_config["resources"]["minimum_free_disk_gib"]

        optimized.validate_bucket(0, n_buckets)

        if compression not in {"zstd", "snappy", "uncompressed"}:
            raise ValueError("Unsupported compression.")

        ensure_disk_capacity(output_directory.parent, minimum)

        source_columns = benchmark.schema(
            connection,
            "train_content_features",
        )

        projection = ", ".join(
            benchmark.quote_identifier(name) for name, _ in source_columns
        )

        partition_column = "__affinity_bucket"

        if partition_column in dict(source_columns):
            raise ValueError("Partition column already exists.")

        started = perf_counter()
        content_read_seconds = 0.0

        with TemporaryDirectory(
            prefix="affinity_content_",
            dir=output_directory.parent,
        ) as temporary:
            partition_root = Path(temporary) / "partitions"

            partition_started = perf_counter()

            connection.execute(f"""
                COPY (
                    SELECT *,
                        CAST(
                            HASH(userId) % {n_buckets}
                            AS INTEGER
                        ) AS {partition_column}
                    FROM train_content_features
                )
                TO {sql_literal(str(partition_root))}
                (
                    FORMAT PARQUET,
                    PARTITION_BY ({partition_column}),
                    COMPRESSION {compression}
                )
            """)

            metrics["content_partition_seconds"] = round(
                perf_counter() - partition_started, 4
            )

            partition_files = list(partition_root.rglob("*.parquet"))

            metrics["content_partition_files"] = len(partition_files)

            metrics["content_partition_size_mib"] = round(
                sum(path.stat().st_size for path in partition_files) / 1024**2,
                4,
            )

            def read_content_batch(con, bucket, total_buckets):
                nonlocal content_read_seconds

                optimized.validate_bucket(bucket, total_buckets)

                if total_buckets != n_buckets:
                    raise ValueError("Bucket configuration changed.")

                batch_started = perf_counter()

                bucket_directory = partition_root / f"{partition_column}={bucket}"

                files = sorted(bucket_directory.glob("*.parquet"))

                if files:
                    con.execute(
                        f"""
                        CREATE OR REPLACE TEMP TABLE
                            train_content_batch AS
                        SELECT {projection}
                        FROM read_parquet(
                            ?,
                            hive_partitioning = false
                        )
                        """,
                        [[str(path) for path in files]],
                    )
                else:
                    con.execute("""
                        CREATE OR REPLACE TEMP TABLE
                            train_content_batch AS
                        SELECT *
                        FROM train_content_features
                        WHERE FALSE
                    """)

                content_read_seconds += perf_counter() - batch_started

            with patch.object(
                optimized,
                "build_training_content_batch",
                read_content_batch,
            ):
                inventory = original_materializer(
                    connection,
                    config,
                    optimization_config,
                    output_directory,
                )

            metrics["partitioned_content_read_seconds"] = round(content_read_seconds, 4)

        metrics["candidate_materialization_seconds"] = round(
            perf_counter() - started, 4
        )

        return inventory

    def write_experimental_report(report, destination):
        report.update(metrics)

        report["timing_scope"] += " Includes one-time physical content partitioning."

        destination = destination.parent / "affinity_partitioned" / destination.name

        original_writer(report, destination)

        print(f"\nExperimental report saved: {destination}")

    with (
        patch.object(
            benchmark,
            "materialize_training_affinity",
            partitioned_materializer,
        ),
        patch.object(
            benchmark,
            "write_report",
            write_experimental_report,
        ),
    ):
        return benchmark.run_benchmark(
            sample_percentage,
            user_buckets,
            order,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--sample-percentage",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--user-buckets",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--order",
        choices=["reference-first", "optimized-first"],
        default="reference-first",
    )

    args = parser.parse_args()

    report = run_experiment(
        args.sample_percentage,
        args.user_buckets,
        args.order,
    )

    print(json.dumps(report, indent=2, allow_nan=False))

    if report["status"] != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
