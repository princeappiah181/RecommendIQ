"""Export a small, user-history-free live bundle from a verified portable model."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

from live_demo.engine import (
    DB,
    FILES,
    ITEM_ARRAYS,
    TABLES,
    VERSION,
    LiveEngine,
    digest,
    file_info,
)
from src.data.ingest import sql_literal
from src.models.dataset import FEATURE_COLUMNS
from src.models.portable_inference import (
    DB_FILE,
    PortableRecommendationEngine,
    load_portable_assets,
    write_catalog,
)

DEFAULT_SOURCE = Path("models/serving/recommendiq_frozen_v1")
DEFAULT_DEST = Path("models/serving/recommendiq_live_v1")


def export_database(source, destination):
    """Construct a NEW DB; never copy a DB that contains historical user rows."""
    with duckdb.connect(str(destination)) as con:
        con.execute("SET threads = 1").fetchall()
        con.execute(
            f"ATTACH {sql_literal(str(source))} AS source_db (READ_ONLY)"
        ).fetchall()
        for table in TABLES:
            restriction = (
                " SEMI JOIN source_db.main.serving_movies USING (movieId)"
                if table in {"movie_content_features", "movie_genre_bridge"}
                else ""
            )
            con.execute(f"""
                CREATE TABLE "{table}" AS
                SELECT * FROM source_db.main."{table}"{restriction}
            """).fetchall()
        con.execute("DETACH source_db").fetchall()
        con.execute("CHECKPOINT").fetchall()


def verify_cold_parity(original, demo):
    """Compare top-20 cold outputs and the fixed budget with the original policy."""
    user_id = original.provenance["max_training_user_id"] + 1
    expected = original.recommend(user_id, 200)
    # Demo's public output cap is 20. Validate exact top-20, including retrieval
    # rank and raw model score; separately verify the 200-candidate budget.
    actual, _ = demo.recommend([], 20)
    if not expected.user_is_cold or not actual.user_is_cold:
        raise ValueError("Cold-start verification used a non-cold profile.")
    if expected.candidate_count != 200 or actual.candidate_count != 200:
        raise ValueError("Candidate budget differs.")
    if expected.recommendations[:20] != actual.recommendations:
        raise ValueError("Cold-start top-20 recommendations differ.")


def build(source, destination, source_pin):
    source = source.resolve()
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError("Destination already exists; use a new bundle path.")
    if not source_pin or len(source_pin) != 64:
        raise ValueError("Set RECOMMENDIQ_BUNDLE_SHA256 to the verified source pin.")
    source, original_manifest, catalog, factors, ranker = load_portable_assets(
        source, source_pin
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="recommendiq_live_", dir=destination.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        export_database(source / DB_FILE, stage / DB)
        write_catalog(stage / "catalog.npz", catalog)
        np.savez_compressed(
            stage / "item_factors.npz",
            **{name: getattr(factors, name) for name in ITEM_ARRAYS},
        )
        # Export the original trained booster in XGBoost's native model format.
        ranker.save_model(stage / "ranker.ubj")
        manifest = {
            "version": VERSION,
            "task": "live_profile_inference",
            "historical_user_rows_included": False,
            "source_bundle_sha256": source_pin,
            "feature_columns": list(FEATURE_COLUMNS),
            "candidate_budget": 200,
            "policy": "retrieval_ranker_all_users_a25",
            "query_timestamp": original_manifest["query_timestamp"],
            "feature_config": original_manifest["feature_config"],
            "retrieval_settings": original_manifest["retrieval_settings"],
            "hybrid_settings": original_manifest["hybrid_settings"],
            "training_rows": original_manifest["provenance"]["training_rows"],
            "training_catalog_movies": len(catalog.movie_ids),
            "files": {name: file_info(stage / name) for name in FILES},
        }
        path = stage / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        pin = digest(path)
        demo = LiveEngine.open(stage, pin)
        with PortableRecommendationEngine.open(source, source_pin) as original:
            verify_cold_parity(original, demo)
        favorites = list(demo.options(3))
        result, latency = demo.recommend(favorites, 20)
        repeated, _ = demo.recommend(favorites, 10)
        if (
            not result.retrieval_personalized
            or result.user_is_cold
            or result.candidate_count != 200
            or result.recommendations[:10] != repeated.recommendations
            or {r.movie_id for r in result.recommendations}.intersection(favorites)
        ):
            raise ValueError("Live synthetic profile smoke failed.")
        stage.rename(destination)
    return {
        "status": "passed",
        "bundle": str(destination),
        "manifest_sha256": pin,
        "payload_mib": round(
            sum(v["size_bytes"] for v in manifest["files"].values()) / 2**20, 3
        ),
        "cold_top20_exact_parity": True,
        "synthetic_profile_repeat_prefix": True,
        "synthetic_favorites_excluded": True,
        "synthetic_query_ms": round(latency, 3),
        "historical_user_rows_included": False,
        "files": manifest["files"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                args.source, args.destination, os.getenv("RECOMMENDIQ_BUNDLE_SHA256")
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
