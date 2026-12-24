"""Pure presentation helpers; never change or recompute ranking scores."""

from datetime import UTC, datetime

import pandas as pd

DEMO_USERS = {
    "Warm user · 3799": 3799,
    "Cold user · 290": 290,
    "Unseen user · 200949": 200949,
}
CUSTOM_USER = "Custom user ID"


def utc_label(timestamp):
    return datetime.fromtimestamp(timestamp, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def recommendation_table(items):
    """Rank movement is positive when the final ranking promotes an item."""
    columns = [
        "Rank",
        "Movie",
        "Genres",
        "Score",
        "Retrieval rank",
        "Rank movement",
        "Movie ID",
    ]
    rows = [
        {
            "Rank": item.rank,
            "Movie": item.title,
            "Genres": item.genres.replace("|", ", "),
            "Score": item.score,
            "Retrieval rank": item.retrieval_rank,
            "Rank movement": item.retrieval_rank - item.rank,
            "Movie ID": item.movie_id,
        }
        for item in items
    ]
    return pd.DataFrame(rows, columns=columns)


def cohort_label(result):
    if result.user_is_cold:
        return "Cold start · popularity fallback"
    if result.retrieval_personalized:
        return "Warm user · personalized retrieval"
    return "Warm user · retrieval fallback"
