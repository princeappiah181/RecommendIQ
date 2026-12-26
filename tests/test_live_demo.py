"""Synthetic fixture tests: genuine booster execution, no real MovieLens records."""

import json

import duckdb
import numpy as np
import pytest
from xgboost import XGBRanker

from live_demo.engine import (
    DB,
    FILES,
    ITEM_ARRAYS,
    VERSION,
    LiveEngine,
    digest,
    file_info,
)
from scripts.build_live_demo import export_database, verify_cold_parity
from src.features.history import load_feature_config
from src.models.candidate_features import prepare_snapshots
from src.models.collaborative_retrieval import CollaborativeGenerator, LatentFactors
from src.models.dataset import FEATURE_COLUMNS
from src.models.hybrid_retrieval import HybridGenerator, load_hybrid_config
from src.models.portable_inference import (
    PortableRecommendationEngine,
    create_serving_database,
    write_catalog,
)
from src.models.retrieval import CandidateGenerator, Catalog, load_retrieval_config


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    work = tmp_path_factory.mktemp("live_demo")
    source = work / "original.duckdb"
    target = work / "demo"
    target.mkdir()
    n = 240
    ids = np.arange(1, n + 1, dtype=np.int32)
    config = load_feature_config()
    ts = 1538551306
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(n, 4)).astype(np.float32)
    catalog = Catalog(
        ids, np.full(n, 2), np.full(n, 1), np.zeros((n, 19), dtype=np.uint8)
    )
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE train_split (
                userId INTEGER, movieId INTEGER, rating FLOAT, timestamp BIGINT,
                liked UTINYINT, relevance UTINYINT
            );
            CREATE TABLE movies (movieId INTEGER, title VARCHAR, genres VARCHAR);
        """).fetchall()
        con.executemany(
            "INSERT INTO train_split VALUES (?, ?, ?, ?, ?, ?)",
            [
                (user, int(movie), rating, ts - 1, liked, relevance)
                for movie in ids
                for user, rating, liked, relevance in (
                    (1001, 5.0, 1, 3),
                    (1002, 2.0, 0, 0),
                )
            ],
        ).fetchall()
        con.executemany(
            "INSERT INTO movies VALUES (?, ?, ?)",
            [
                (int(i), f"Example {i} (2000)", "Action" if i % 2 else "Comedy")
                for i in ids
            ],
        ).fetchall()
        prepare_snapshots(con, config)
        create_serving_database(con, source, ts - 1, 2 * n, catalog)
    export_database(source, target / DB)
    write_catalog(target / "catalog.npz", catalog)
    factors = LatentFactors(
        np.array([1001, 1002]),
        ids,
        np.ones((2, 4), dtype=np.float32),
        vectors,
        np.ones(n, dtype=np.int64),
        np.ones(4, dtype=np.float32),
    )
    np.savez_compressed(
        target / "item_factors.npz",
        **{name: getattr(factors, name) for name in ITEM_ARRAYS},
    )
    ranker = XGBRanker(n_estimators=3, max_depth=2, n_jobs=1, random_state=42)
    ranker.fit(
        rng.normal(size=(40, len(FEATURE_COLUMNS))).astype(np.float32),
        np.tile(np.arange(4), 10),
        group=[20, 20],
    )
    ranker.save_model(target / "ranker.ubj")
    manifest = {
        "version": VERSION,
        "task": "live_profile_inference",
        "historical_user_rows_included": False,
        "feature_columns": list(FEATURE_COLUMNS),
        "candidate_budget": 200,
        "policy": "retrieval_ranker_all_users_a25",
        "query_timestamp": ts,
        "feature_config": {
            key: config[key] for key in ("history", "content", "genre_affinity")
        },
        "retrieval_settings": load_retrieval_config("configs/retrieval.yaml"),
        "hybrid_settings": load_hybrid_config("configs/hybrid_retrieval.yaml"),
        "training_rows": 480,
        "training_catalog_movies": n,
        "files": {name: file_info(target / name) for name in FILES},
    }
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    pin = digest(target / "manifest.json")
    engine = LiveEngine.open(target, pin)
    return engine, target, pin, source, factors, ranker


def test_no_user_history_or_embeddings(demo):
    engine, path, *_ = demo
    with duckdb.connect(str(path / DB), read_only=True) as con:
        names = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        assert "serving_history" not in names
        assert "user_history_snapshot" not in names
        assert "user_genre_snapshot" not in names
    assert not {"user_ids", "user_vectors"} & engine.item_arrays.keys()


def test_cold_runs_actual_ranker(demo):
    engine, *_ = demo
    result, elapsed = engine.recommend([], 20)
    assert result.user_is_cold
    assert not result.retrieval_personalized
    assert result.candidate_count == 200
    assert len(result.recommendations) == 20
    assert elapsed > 0
    assert np.isfinite([row.ranker_score for row in result.recommendations]).all()


def test_personalization_excludes_seeds_and_is_deterministic(demo):
    engine, *_ = demo
    favorites = [3, 8, 12]
    result, _ = engine.recommend(favorites, 20)
    prefix, _ = engine.recommend(favorites[::-1], 10)
    changed, _ = engine.recommend([100, 120, 140], 20)
    assert result.retrieval_personalized
    assert not result.user_is_cold
    assert result.candidate_count == 200
    assert not {row.movie_id for row in result.recommendations} & set(favorites)
    assert result.recommendations[:10] == prefix.recommendations
    assert changed.recommendations != result.recommendations


@pytest.mark.parametrize("favorites", [[1, 1], [999], [True], list(range(1, 14))])
def test_bad_profiles_rejected(demo, favorites):
    engine, *_ = demo
    with pytest.raises(ValueError):
        engine.recommend(favorites)


def test_integrity_pin_rejected(demo):
    _, path, *_ = demo
    with pytest.raises(ValueError, match="integrity"):
        LiveEngine.open(path, "0" * 64)


def test_request_does_not_write_payload(demo):
    engine, path, pin, *_ = demo
    engine.recommend([30, 50], 5)
    assert digest(path / "manifest.json") == pin
    assert {name: file_info(path / name) for name in FILES} == engine.manifest["files"]


def test_exact_cold_parity_with_original_engine(demo):
    engine, _, _, source, factors, original_ranker = demo
    settings = engine.manifest["retrieval_settings"]
    generator = HybridGenerator(
        CollaborativeGenerator(engine.catalog, factors),
        CandidateGenerator(
            engine.catalog, settings["smoothing"], settings["content_weight"]
        ),
        engine.manifest["hybrid_settings"],
    )
    with PortableRecommendationEngine(
        duckdb.connect(str(source), read_only=True),
        generator,
        original_ranker,
        engine.movies,
        engine.manifest["feature_config"],
        engine.manifest["query_timestamp"],
        1,
        {"max_training_user_id": 1002},
    ) as original:
        verify_cold_parity(original, engine)


def test_invalid_top_k(demo):
    engine, *_ = demo
    for k in (0, 21, True):
        with pytest.raises(ValueError):
            engine.recommend([], k)
