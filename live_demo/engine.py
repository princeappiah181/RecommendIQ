"""Live catalog retrieval and ranking for visitor-supplied hypothetical profiles."""

import hashlib
import json
from pathlib import Path
from threading import RLock
from time import perf_counter

import duckdb
import numpy as np
from threadpoolctl import threadpool_limits
from xgboost import XGBRanker

from src.features.affinity import build_frozen_genre_snapshot
from src.features.history import entity_aggregations
from src.models.collaborative_retrieval import CollaborativeGenerator, LatentFactors
from src.models.dataset import FEATURE_COLUMNS
from src.models.hybrid_retrieval import HybridGenerator
from src.models.inference import RecommendationEngine
from src.models.portable_inference import read_catalog
from src.models.retrieval import CandidateGenerator

VERSION = "1.0.0"
DB = "catalog.duckdb"
FILES = (DB, "catalog.npz", "item_factors.npz", "ranker.ubj")
TABLES = (
    "movie_history_snapshot",
    "global_history_snapshot",
    "movie_content_features",
    "movie_genre_bridge",
    "serving_movies",
)
ITEM_ARRAYS = ("movie_ids", "movie_vectors", "item_support", "singular_values")
PROFILE_ID = 1  # A request-local synthetic key, never a real MovieLens user.
MAX_FAVORITES = 12
MAX_TOP_K = 20


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def file_info(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Invalid live-demo file.")
    return {"sha256": digest(path), "size_bytes": path.stat().st_size}


def validate_favorites(catalog, favorites):
    if len(favorites) > MAX_FAVORITES or any(type(v) is not int for v in favorites):
        raise ValueError("Choose up to 12 distinct catalog movies.")
    if len(set(favorites)) != len(favorites):
        raise ValueError("Choose distinct movies.")
    ids = np.array(sorted(favorites), dtype=np.int64)
    catalog.indices(ids)
    return ids


def profile_factors(catalog, item_arrays, ids):
    """Fold positive preferences into the trained right-singular-vector basis.

    TruncatedSVD.transform multiplies a positive interaction row by V.
    The sum of liked item vectors is exactly that projection for a binary row.
    The ranker is frozen; this new-user adapter is not independently evaluated.
    """
    vectors = item_arrays["movie_vectors"]
    positions = catalog.indices(ids)
    vector = vectors[positions].sum(axis=0, dtype=np.float32)
    return LatentFactors(
        user_ids=np.array([PROFILE_ID], dtype=np.int32),
        movie_ids=catalog.movie_ids,
        user_vectors=vector.reshape(1, -1),
        movie_vectors=vectors,
        item_support=item_arrays["item_support"],
        singular_values=item_arrays["singular_values"],
    )


def prepare_profile(connection, favorites, timestamp, config):
    """Materialize ephemeral synthetic inputs, not historical user records."""
    connection.execute("""
        CREATE TEMP TABLE train_split (
            userId INTEGER, movieId INTEGER, rating FLOAT,
            timestamp BIGINT, liked UTINYINT, relevance UTINYINT
        )
    """).fetchall()
    # Timestamp-only sentinel permits the unchanged temporal evaluation guards.
    # NULL identity/rating means it never joins the synthetic user's snapshots.
    connection.execute(
        "INSERT INTO train_split VALUES (NULL, NULL, NULL, ?, NULL, NULL)",
        [timestamp - 1],
    ).fetchall()
    if len(favorites):
        connection.executemany(
            "INSERT INTO train_split VALUES (?, ?, 5.0, ?, 1, 3)",
            [(PROFILE_ID, int(movie), timestamp - 86400) for movie in favorites],
        ).fetchall()
    stats = entity_aggregations(
        "user", float(config["history"]["positive_rating_threshold"])
    )
    connection.execute(f"""
        CREATE TEMP TABLE user_history_snapshot AS
        SELECT userId, {stats}
        FROM train_split WHERE userId IS NOT NULL GROUP BY userId
    """).fetchall()
    build_frozen_genre_snapshot(connection, config["genre_affinity"])
    connection.execute("SELECT 1").fetchall()


class LiveEngine:
    """Read-only shared model, separate temporary database state per request."""

    def __init__(self, directory, manifest, catalog, item_arrays, ranker, movies):
        self.directory = directory
        self.manifest = manifest
        self.catalog = catalog
        self.item_arrays = item_arrays
        self.ranker = ranker
        self.movies = movies
        self.lock = RLock()

    @classmethod
    def open(cls, directory, pin):
        directory = Path(directory).resolve()
        if (
            not isinstance(pin, str)
            or len(pin) != 64
            or any(c not in "0123456789abcdef" for c in pin)
        ):
            raise ValueError("A trusted live-demo manifest SHA256 is required.")
        manifest_path = directory / "manifest.json"
        if file_info(manifest_path)["sha256"] != pin:
            raise ValueError("Live-demo manifest integrity check failed.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest["version"] != VERSION
            or manifest["task"] != "live_profile_inference"
            or manifest["feature_columns"] != list(FEATURE_COLUMNS)
            or manifest["candidate_budget"] != 200
            or manifest["policy"] != "retrieval_ranker_all_users_a25"
            or manifest["historical_user_rows_included"] is not False
            or set(manifest["files"]) != set(FILES)
            or {p.name for p in directory.iterdir()} != {*FILES, "manifest.json"}
        ):
            raise ValueError("Live-demo bundle contract mismatch.")
        for name in FILES:
            if file_info(directory / name) != manifest["files"][name]:
                raise ValueError(f"Live-demo payload integrity check failed: {name}")
        catalog = read_catalog(directory / "catalog.npz")
        with np.load(directory / "item_factors.npz", allow_pickle=False) as archive:
            if set(archive.files) != set(ITEM_ARRAYS):
                raise ValueError("Only item factor arrays may be included.")
            arrays = {key: archive[key] for key in ITEM_ARRAYS}
        if not np.array_equal(arrays["movie_ids"], catalog.movie_ids):
            raise ValueError("Movie factors and catalog differ.")
        profile_factors(catalog, arrays, np.array([], dtype=np.int64))
        ranker = XGBRanker(n_jobs=1)
        ranker.load_model(directory / "ranker.ubj")
        ranker.set_params(n_jobs=1)
        if ranker.get_booster().num_features() != len(FEATURE_COLUMNS):
            raise ValueError("Unexpected ranker feature count.")
        with duckdb.connect(str(directory / DB), read_only=True) as con:
            observed = {
                row[0]
                for row in con.execute("""
                    SELECT table_name FROM information_schema.tables
                    WHERE table_schema = 'main' AND table_type = 'BASE TABLE'
                """).fetchall()
            }
            if observed != set(TABLES):
                raise ValueError("Unexpected tables in live-demo catalog.")
            for table in TABLES:
                schema = con.execute(f'DESCRIBE SELECT * FROM "{table}"').fetchall()
                if any(row[0].lower().replace("_", "") == "userid" for row in schema):
                    raise ValueError("Historical user columns are not allowed.")
            rows = con.execute("""
                SELECT movieId, title, genres FROM serving_movies ORDER BY movieId
            """).fetchall()
            if not np.array_equal([row[0] for row in rows], catalog.movie_ids):
                raise ValueError("Movie display catalog differs.")
        movies = {int(movie): (title, genres) for movie, title, genres in rows}
        return cls(directory, manifest, catalog, arrays, ranker, movies)

    def options(self, limit=1500):
        """Popular, factor-supported movies with readable titles for selection."""
        order = np.lexsort((self.catalog.movie_ids, -self.catalog.counts))
        supported = self.item_arrays["item_support"] > 0
        return {
            int(movie): self.movies[int(movie)][0]
            for movie in self.catalog.movie_ids[order[supported[order]][:limit]]
        }

    def recommend(self, favorites, top_k=10):
        if type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K:
            raise ValueError("Request between 1 and 20 recommendations.")
        ids = validate_favorites(self.catalog, favorites)
        started = perf_counter()
        timestamp = self.manifest["query_timestamp"]
        config = self.manifest["feature_config"]
        retrieval = self.manifest["retrieval_settings"]
        with self.lock, threadpool_limits(limits=1):
            con = duckdb.connect(str(self.directory / DB), read_only=True)
            try:
                con.execute("SET threads = 1").fetchall()
                con.execute("SET memory_limit = '256MB'").fetchall()
                con.execute("SET max_temp_directory_size = '0B'").fetchall()
                prepare_profile(con, ids, timestamp, config)
                generator = HybridGenerator(
                    CollaborativeGenerator(
                        self.catalog,
                        profile_factors(self.catalog, self.item_arrays, ids),
                    ),
                    CandidateGenerator(
                        self.catalog,
                        retrieval["smoothing"],
                        retrieval["content_weight"],
                    ),
                    self.manifest["hybrid_settings"],
                )
                # For a cold synthetic user use a nonmatching factor key. The original
                # generator consequently takes its exact popularity fallback.
                query_id = PROFILE_ID if len(ids) else PROFILE_ID + 1
                with RecommendationEngine(
                    con, generator, self.ranker, self.movies, config, timestamp, 1, {}
                ) as engine:
                    result = engine.recommend(query_id, top_k)
            finally:
                con.close()
        return result, (perf_counter() - started) * 1000
