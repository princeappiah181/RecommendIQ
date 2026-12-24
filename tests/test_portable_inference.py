"""Portable database, integrity, query isolation and exact engine parity."""

from types import SimpleNamespace

import duckdb
import numpy as np
import pytest

from src.features.history import load_feature_config
from src.models.candidate_features import prepare_snapshots
from src.models.inference import RecommendationEngine
from src.models.portable_inference import (
    DB_FILE,
    FILES,
    POLICY,
    SNAPSHOTS,
    PortableRecommendationEngine,
    create_serving_database,
    inventory_file,
    prepare_query_training,
    read_catalog,
    verify_bundle_files,
    write_catalog,
)
from src.models.retrieval import Catalog

TRAIN_END = 1500000600
TIMESTAMP = TRAIN_END + 1
MOVIES = np.array([10, 20, 30, 40, 50], dtype=np.int32)


def catalog():
    return Catalog(
        MOVIES,
        np.array([2, 1, 1, 1, 1]),
        np.array([2, 0, 1, 1, 0]),
        np.zeros((5, 19), dtype=np.uint8),
    )


def test_catalog_roundtrip(tmp_path):
    path = tmp_path / "catalog.npz"
    original = catalog()
    write_catalog(path, original)
    restored = read_catalog(path)
    for name in ("movie_ids", "counts", "positive_counts", "genres"):
        np.testing.assert_array_equal(getattr(restored, name), getattr(original, name))


def test_catalog_invalid_inventory_rejected(tmp_path):
    path = tmp_path / "catalog.npz"
    np.savez(path, movie_ids=MOVIES)
    with pytest.raises(ValueError, match="inventory|arrays"):
        read_catalog(path)


def make_integrity_fixture(directory):
    for name in FILES:
        (directory / name).write_bytes(name.encode())
    (directory / "manifest.json").write_text("{}", encoding="utf-8")
    return {"files": {name: inventory_file(directory / name) for name in FILES}}


def test_all_bundle_files_verified(tmp_path):
    manifest = make_integrity_fixture(tmp_path)
    verify_bundle_files(tmp_path, manifest)
    pin = inventory_file(tmp_path / "manifest.json")["sha256"]
    verify_bundle_files(tmp_path, manifest, pin)
    with pytest.raises(ValueError, match="trusted pin"):
        verify_bundle_files(tmp_path, manifest, "bad")


def test_corrupted_payload_rejected(tmp_path):
    manifest = make_integrity_fixture(tmp_path)
    (tmp_path / DB_FILE).write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        verify_bundle_files(tmp_path, manifest)


def test_extra_file_rejected(tmp_path):
    manifest = make_integrity_fixture(tmp_path)
    (tmp_path / "unexpected.txt").write_text("extra", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected"):
        verify_bundle_files(tmp_path, manifest)


def test_missing_payload_rejected(tmp_path):
    manifest = make_integrity_fixture(tmp_path)
    (tmp_path / DB_FILE).unlink()
    with pytest.raises(ValueError, match="missing"):
        verify_bundle_files(tmp_path, manifest)


class FakeGenerator:
    catalog = SimpleNamespace(movie_ids=MOVIES)

    def recommend(self, user, seen, liked, budget):
        assert np.isin(liked, seen).all()
        items = MOVIES[~np.isin(MOVIES, seen)]
        return {POLICY: items[:budget]}, bool(len(seen))


class FakeRanker:
    def predict(self, matrix):
        assert matrix.dtype == np.float32
        assert matrix.shape[1] == 64
        assert np.isfinite(matrix).all()
        return matrix.sum(axis=1, dtype=np.float64)


@pytest.fixture
def fixture_data(tmp_path):
    config = load_feature_config()
    with duckdb.connect() as connection:
        connection.execute("""
            CREATE TABLE train_split (
                userId INTEGER, movieId INTEGER, rating FLOAT, timestamp BIGINT,
                liked UTINYINT, relevance UTINYINT
            );
            INSERT INTO train_split VALUES
                (1, 10, 4, 1500000100, 1, 2),
                (1, 20, 2, 1500000200, 0, 0),
                (2, 30, 5, 1500000300, 1, 3),
                (2, 40, 4.5, 1500000400, 1, 3),
                (2, 50, 3.0, 1500000500, 0, 1),
                (1, 10, 5, 1500000600, 1, 3);
            CREATE TABLE movies (movieId INTEGER, title VARCHAR, genres VARCHAR);
            INSERT INTO movies VALUES
                (10, 'Example A (1999)', 'Action|Drama'),
                (20, 'Example B (2004)', 'Drama'),
                (30, 'Example C (2010)', 'Action|Comedy'),
                (40, 'Example D (2000)', 'Comedy'),
                (50, 'Example E (2003)', 'Action');
        """).fetchall()
        prepare_snapshots(connection, config)
        movie_metadata = {
            movie: (title, genres)
            for movie, title, genres in connection.execute(
                "SELECT movieId, title, genres FROM movies"
            ).fetchall()
        }
        path = tmp_path / DB_FILE
        inventory = create_serving_database(connection, path, TRAIN_END, 6, catalog())
        base = RecommendationEngine(
            connection,
            FakeGenerator(),
            FakeRanker(),
            movie_metadata,
            config,
            TIMESTAMP,
            1,
            {},
        )
        portable = PortableRecommendationEngine(
            duckdb.connect(str(path), read_only=True),
            FakeGenerator(),
            FakeRanker(),
            movie_metadata,
            config,
            TIMESTAMP,
            1,
            {},
        )
        try:
            yield base, portable, path, inventory
        finally:
            portable.close()
            # The fixture context owns the original connection.
            base.close()


def test_store_latest_history_and_snapshot_counts(fixture_data):
    _, _, path, inventory = fixture_data
    assert inventory["serving_history"]["rows"] == 5
    assert inventory["serving_boundary"]["rows"] == 1
    assert all(name in inventory for name in SNAPSHOTS)
    with duckdb.connect(str(path), read_only=True) as connection:
        assert connection.execute("""
            SELECT liked, timestamp FROM serving_history
            WHERE userId=1 AND movieId=10
        """).fetchall() == [(1, TRAIN_END)]
        assert (
            connection.execute("SELECT COUNT(*) FROM serving_movies").fetchall()[0][0]
            == 5
        )
        assert [
            row[0]
            for row in connection.execute(
                "DESCRIBE SELECT * FROM serving_history"
            ).fetchall()
        ] == ["userId", "movieId", "liked", "timestamp"]


@pytest.mark.parametrize("user_id", [1, 2, 9])
def test_query_local_training_boundary(fixture_data, user_id):
    _, portable, _, _ = fixture_data
    connection = portable._connection
    prepare_query_training(connection, user_id, TRAIN_END)
    try:
        assert (
            connection.execute("SELECT MAX(timestamp) FROM train_split").fetchall()[0][
                0
            ]
            == TRAIN_END
        )
        rows = connection.execute(
            """
            SELECT movieId FROM train_split WHERE userId=? ORDER BY movieId
        """,
            [user_id],
        ).fetchall()
        expected = {1: [(10,), (20,)], 2: [(30,), (40,), (50,)], 9: []}
        assert rows == expected[user_id]
    finally:
        connection.execute("DROP TABLE train_split").fetchall()


def test_portable_engine_exact_parity_and_query_cleanup(fixture_data):
    base, portable, path, _ = fixture_data
    before = inventory_file(path)
    for user in (1, 2, 9, 1):
        original = base.recommend(user, 200)
        candidate = portable.recommend(user, 200)
        assert candidate.recommendations == original.recommendations
        assert candidate.user_is_cold == original.user_is_cold
        assert candidate.training_seen_movies == original.training_seen_movies
        assert candidate.retrieval_personalized == original.retrieval_personalized
        assert candidate.candidate_count == original.candidate_count
        assert (
            portable._connection.execute("""
            SELECT COUNT(*) FROM information_schema.tables
            WHERE table_name IN ('train_split', 'candidate_requests', 'candidate_keys')
        """).fetchall()[0][0]
            == 0
        )
    assert (
        portable.recommend(1, 1).recommendations
        == base.recommend(1, 200).recommendations[:1]
    )
    assert inventory_file(path) == before


def test_portable_close_is_idempotent(fixture_data):
    _, portable, _, _ = fixture_data
    portable.close()
    portable.close()
    with pytest.raises(RuntimeError, match="closed"):
        portable.recommend(1, 1)
