"""Model-ready feature validation and chronological integrity checks."""

from typing import Any

import duckdb

from src.features.affinity import AFFINITY_FEATURES
from src.features.content import CONTENT_FEATURES
from src.features.history import HISTORICAL_FEATURES, INTERACTION_COLUMNS

PARTITIONS = ("train", "validation", "test")
KEYS = ("userId", "movieId", "timestamp")
FEATURE_COLUMNS = HISTORICAL_FEATURES + CONTENT_FEATURES + AFFINITY_FEATURES
OUTPUT_COLUMNS = INTERACTION_COLUMNS + FEATURE_COLUMNS


def quote_identifier(name: str) -> str:
    """Safely quote a SQL column or relation identifier."""
    return '"' + name.replace('"', '""') + '"'


def relation_schema(connection, relation: str) -> list[tuple[str, str]]:
    """Return the ordered schema, including DuckDB types."""
    return [
        (row[0], row[1])
        for row in connection.execute(
            f"DESCRIBE {quote_identifier(relation)}"
        ).fetchall()
    ]


def validate_split_boundaries(connection) -> dict[str, dict[str, Any]]:
    """Require nonempty, strictly chronological input partitions."""
    summary = {}
    previous_end = None

    for partition in PARTITIONS:
        count, start, end, nulls = connection.execute(f"""
            SELECT COUNT(*), MIN(timestamp), MAX(timestamp),
                COUNT(*) FILTER (WHERE timestamp IS NULL)
            FROM {partition}_split
        """).fetchone()
        if not count or nulls or start is None or end is None:
            raise RuntimeError(f"{partition}: empty split or invalid timestamps.")
        if previous_end is not None and start <= previous_end:
            raise RuntimeError(f"{partition}: overlapping chronological splits.")
        summary[partition] = {
            "rows": int(count),
            "first_timestamp": int(start),
            "last_timestamp": int(end),
        }
        previous_end = end

    return summary


def _duplicate_or_null_keys(connection, relation: str) -> int:
    keys = ", ".join(KEYS)
    null_keys = " OR ".join(f"{key} IS NULL" for key in KEYS)
    return connection.execute(f"""
        SELECT COUNT(*) FROM (
            SELECT {keys}
            FROM {relation}
            GROUP BY {keys}
            HAVING COUNT(*) > 1 OR {null_keys}
        )
    """).fetchone()[0]


def _validate_interactions(connection, source: str, observed: str, buckets: int):
    """Use user-preserving batches to check keys and original values exactly."""
    projection = ", ".join(quote_identifier(col) for col in INTERACTION_COLUMNS)
    keys = ", ".join(KEYS)
    conditions = " OR ".join(
        f"s.{quote_identifier(col)} IS DISTINCT FROM o.{quote_identifier(col)}"
        for col in INTERACTION_COLUMNS
        if col not in KEYS
    )
    checked = 0

    for bucket in range(buckets):
        try:
            for name, relation in (
                ("feature_validation_source", source),
                ("feature_validation_output", observed),
            ):
                connection.execute(f"""
                    CREATE OR REPLACE TEMP TABLE {name} AS
                    SELECT {projection}
                    FROM {quote_identifier(relation)}
                    WHERE HASH(userId) % {buckets} = {bucket}
                """)
                if _duplicate_or_null_keys(connection, name):
                    raise RuntimeError(f"{name}: duplicate or null interaction keys.")

            source_count = connection.execute(
                "SELECT COUNT(*) FROM feature_validation_source"
            ).fetchone()[0]
            output_count = connection.execute(
                "SELECT COUNT(*) FROM feature_validation_output"
            ).fetchone()[0]
            if source_count != output_count:
                raise RuntimeError(f"Bucket {bucket}: row conservation failed.")
            missing = connection.execute(f"""
                SELECT COUNT(*) FROM feature_validation_source
                ANTI JOIN feature_validation_output USING ({keys})
            """).fetchone()[0]
            if missing:
                raise RuntimeError(f"Bucket {bucket}: missing interaction keys.")
            changed = connection.execute(f"""
                SELECT COUNT(*) FROM feature_validation_source s
                JOIN feature_validation_output o USING ({keys})
                WHERE {conditions}
            """).fetchone()[0]
            if changed:
                raise RuntimeError(f"Bucket {bucket}: original values changed.")
            checked += source_count
        finally:
            connection.execute("DROP TABLE IF EXISTS feature_validation_source")
            connection.execute("DROP TABLE IF EXISTS feature_validation_output")

    return checked


def _validate_global_history(connection, partition: str, relation: str) -> None:
    """Independently verify strict prior-timestamp global history counts."""
    observed = quote_identifier(relation)
    if partition == "train":
        invalid = connection.execute(f"""
            WITH counts AS (
                SELECT timestamp, COUNT(*) AS n
                FROM train_split
                GROUP BY timestamp
            ), historical AS (
                SELECT timestamp, COALESCE(SUM(n) OVER (
                    ORDER BY timestamp ROWS BETWEEN UNBOUNDED PRECEDING
                    AND 1 PRECEDING
                ), 0) AS expected_count
                FROM counts
            )
            SELECT COUNT(*) FROM {observed} o
            LEFT JOIN historical h USING (timestamp)
            WHERE h.timestamp IS NULL
                OR o.global_rating_count IS DISTINCT FROM h.expected_count
        """).fetchone()[0]
    else:
        expected_count = connection.execute(
            "SELECT COUNT(*) FROM train_split"
        ).fetchone()[0]
        invalid = connection.execute(
            f"""
            SELECT COUNT(*) FROM {observed}
            WHERE global_rating_count IS DISTINCT FROM ?
        """,
            [expected_count],
        ).fetchone()[0]

    if invalid:
        raise RuntimeError(f"{partition}: global historical count mismatch.")


def validate_feature_partition(
    connection: duckdb.DuckDBPyConnection,
    partition: str,
    observed_relation: str,
    *,
    validation_buckets: int = 4,
) -> dict[str, Any]:
    """Check schema, keys, original targets, finite values and temporal invariants.

    Quality checks do not replace feature-specific point-in-time unit tests
    or the reference-equivalence benchmarks.
    """
    if partition not in PARTITIONS:
        raise ValueError("Invalid feature partition.")
    if type(validation_buckets) is not int or validation_buckets < 1:
        raise ValueError("Validation buckets must be a positive integer.")

    source = f"{partition}_split"
    source_schema = relation_schema(connection, source)
    observed_schema = relation_schema(connection, observed_relation)
    source_types = dict(source_schema)

    if tuple(name for name, _ in observed_schema) != OUTPUT_COLUMNS:
        raise RuntimeError(f"{partition}: unexpected feature schema.")
    if observed_schema[: len(INTERACTION_COLUMNS)] != [
        (column, source_types[column]) for column in INTERACTION_COLUMNS
    ]:
        raise RuntimeError(f"{partition}: original column types changed.")

    observed = quote_identifier(observed_relation)
    count = connection.execute(f"SELECT COUNT(*) FROM {observed}").fetchone()[0]
    expected = connection.execute(f"SELECT COUNT(*) FROM {source}").fetchone()[0]
    if not expected or count != expected:
        raise RuntimeError(f"{partition}: feature row conservation failed.")

    checked = _validate_interactions(
        connection, source, observed_relation, validation_buckets
    )
    if checked != expected:
        raise RuntimeError(f"{partition}: incomplete interaction validation.")

    invalid_expression = " OR ".join(
        f"NOT COALESCE(ISFINITE(CAST({quote_identifier(col)} AS DOUBLE)), FALSE)"
        for col in FEATURE_COLUMNS + ("rating", "liked", "relevance")
    )
    invalid_rows = connection.execute(f"""
        SELECT COUNT(*) FROM {observed} WHERE {invalid_expression}
    """).fetchone()[0]
    if invalid_rows:
        raise RuntimeError(f"{partition}: null or non-finite feature/target values.")

    # Counts and recencies must be consistent with strictly earlier histories.
    invalid_history = connection.execute(f"""
        SELECT COUNT(*) FROM {observed}
        WHERE global_rating_count < 0
            OR user_rating_count < 0 OR movie_rating_count < 0
            OR user_rating_count > global_rating_count
            OR movie_rating_count > global_rating_count
            OR user_is_cold <> CAST(user_rating_count = 0 AS INTEGER)
            OR movie_is_cold <> CAST(movie_rating_count = 0 AS INTEGER)
            OR (user_rating_count > 0 AND user_days_since_last_rating <= 0)
            OR (movie_rating_count > 0 AND movie_days_since_last_rating <= 0)
            OR user_history_days < 0 OR movie_history_days < 0
            OR affinity_seen_genre_count < 0 OR affinity_unseen_genre_count < 0
            OR affinity_genre_count <> genre_count
            OR affinity_seen_genre_count + affinity_unseen_genre_count
                <> affinity_genre_count
            OR affinity_support_max < 0
            OR affinity_support_max > user_rating_count
            OR affinity_is_cold <> CAST(affinity_seen_genre_count = 0 AS INTEGER)
    """).fetchone()[0]
    if invalid_history:
        raise RuntimeError(f"{partition}: inconsistent historical feature values.")

    _validate_global_history(connection, partition, observed_relation)
    missing_year, missing_genre, future_release = connection.execute(f"""
        SELECT COUNT(*) FILTER (WHERE release_year_is_missing = 1),
            COUNT(*) FILTER (WHERE genre_is_missing = 1),
            COUNT(*) FILTER (WHERE movie_release_in_future = 1)
        FROM {observed}
    """).fetchone()

    return {
        "status": "passed",
        "partition": partition,
        "rows": int(count),
        "validated_rows": int(checked),
        "engineered_features": len(FEATURE_COLUMNS),
        "total_columns": len(OUTPUT_COLUMNS),
        "schema": [{"name": name, "type": dtype} for name, dtype in observed_schema],
        "duplicate_or_null_keys": 0,
        "missing_keys": 0,
        "original_value_mismatches": 0,
        "nonfinite_rows": 0,
        "historical_invariant_failures": 0,
        "global_history_count_mismatches": 0,
        "validation_buckets": validation_buckets,
        "content_diagnostics": {
            "missing_release_year_rows": int(missing_year),
            "missing_genre_rows": int(missing_genre),
            "future_release_rows": int(future_release),
        },
    }
