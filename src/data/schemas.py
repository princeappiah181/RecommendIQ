"""Explicit schemas for MovieLens datasets."""

TABLE_SCHEMAS: dict[str, dict[str, str]] = {
    "ratings": {
        "userId": "INTEGER",
        "movieId": "INTEGER",
        "rating": "FLOAT",
        "timestamp": "BIGINT",
    },
    "movies": {
        "movieId": "INTEGER",
        "title": "VARCHAR",
        "genres": "VARCHAR",
    },
    "tags": {
        "userId": "INTEGER",
        "movieId": "INTEGER",
        "tag": "VARCHAR",
        "timestamp": "BIGINT",
    },
    "links": {
        "movieId": "INTEGER",
        "imdbId": "INTEGER",
        "tmdbId": "INTEGER",
    },
}
