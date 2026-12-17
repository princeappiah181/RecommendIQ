"""Automated exploratory visualizations for RecommendIQ."""

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.analysis.eda import load_eda_config
from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def save_figure(
    fig: plt.Figure,
    directory: Path,
    name: str,
    config: dict[str, Any],
) -> None:
    """Save and close a high-resolution figure."""

    extension = config["format"]

    destination = directory / f"{name}.{extension}"

    fig.tight_layout()

    fig.savefig(
        destination,
        dpi=config["dpi"],
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    logger.info("Saved figure: %s", destination.name)


def run_visualizations(
    config: dict[str, Any],
) -> None:
    """Generate exploratory analysis figures."""

    tables = resolve_path(config["tables_dir"])
    figures = resolve_path(config["figures_dir"])

    figures.mkdir(parents=True, exist_ok=True)

    visual = config["visualization"]

    sns.set_theme(
        style=visual["style"],
        palette="deep",
        context="notebook",
    )

    ratings = pd.read_csv(tables / "rating_distribution.csv")

    targets = pd.read_csv(tables / "target_distribution.csv")

    users = pd.read_csv(tables / "user_activity.csv")

    movies = pd.read_csv(tables / "movie_popularity.csv")

    monthly = pd.read_csv(
        tables / "monthly_activity.csv",
        parse_dates=["month"],
    )

    genres = pd.read_csv(tables / "genre_statistics.csv")

    concentration = pd.read_csv(tables / "popularity_concentration.csv")

    # Figure 1: Rating distribution

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        ratings["rating"].astype(str),
        ratings["percentage"],
    )

    ax.set(
        title="Distribution of Movie Ratings",
        xlabel="Rating",
        ylabel="Percentage of ratings (%)",
    )

    save_figure(fig, figures, "01_rating_distribution", visual)

    # Figure 2: Preference target distribution

    fig, ax = plt.subplots(figsize=(8, 6))

    labels = targets["liked"].map(
        {
            0: "Not liked",
            1: "Liked",
        }
    )

    bars = ax.bar(labels, targets["percentage"])

    ax.bar_label(bars, fmt="%.2f%%", padding=4)

    ax.set(
        title="Observed Preference Class Distribution",
        ylabel="Percentage of ratings (%)",
        ylim=(0, 110),
    )

    save_figure(fig, figures, "02_target_distribution", visual)

    # Figure 3: User activity

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        np.log10(users["n_ratings"] + 1),
        bins=50,
    )

    ax.set(
        title="Distribution of User Activity",
        xlabel="log10(Number of ratings + 1)",
        ylabel="Number of users",
    )

    save_figure(fig, figures, "03_user_activity", visual)

    # Figure 4: Movie popularity

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        np.log10(movies["n_ratings"] + 1),
        bins=50,
    )

    ax.set(
        title="Distribution of Movie Popularity",
        xlabel="log10(Number of ratings + 1)",
        ylabel="Number of movies",
    )

    save_figure(fig, figures, "04_movie_popularity", visual)

    # Figure 5: Most-rated movies

    top_n = config["popularity"]["top_n"]

    top_movies = movies.nlargest(top_n, "n_ratings").sort_values("n_ratings")

    fig, ax = plt.subplots(figsize=(12, 9))

    ax.barh(
        top_movies["title"],
        top_movies["n_ratings"],
    )

    ax.set(
        title=f"Top {top_n} Most-Rated Movies",
        xlabel="Number of ratings",
        ylabel="Movie",
    )

    save_figure(fig, figures, "05_top_movies", visual)

    # Figure 6: Monthly rating activity

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        monthly["month"],
        monthly["n_ratings"],
        linewidth=1.5,
    )

    ax.set(
        title="Monthly MovieLens Rating Activity",
        xlabel="Year",
        ylabel="Number of ratings",
    )

    save_figure(fig, figures, "06_monthly_activity", visual)

    # Figure 7: Genre popularity

    genre_plot = genres.sort_values("n_ratings")

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.barh(
        genre_plot["genre"],
        genre_plot["n_ratings"],
    )

    ax.set(
        title="Movie Rating Interactions by Genre",
        xlabel="Number of ratings",
        ylabel="Genre",
    )

    save_figure(fig, figures, "07_genre_popularity", visual)

    # Figure 8: Popularity concentration

    fig, ax = plt.subplots(figsize=(9, 6))

    labels = concentration["top_movie_percent"].astype(str).add("%")

    bars = ax.bar(
        labels,
        concentration["rating_share_percent"],
    )

    ax.bar_label(bars, fmt="%.1f%%", padding=4)

    ax.set(
        title="Concentration of Ratings Among Popular Movies",
        xlabel="Top percentage of movies",
        ylabel="Share of all ratings (%)",
        ylim=(0, 110),
    )

    save_figure(fig, figures, "08_popularity_concentration", visual)

    logger.info("All eight visualizations generated")


def main() -> None:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(
        description="Generate RecommendIQ EDA visualizations."
    )

    parser.add_argument(
        "--config",
        default="configs/eda.yaml",
    )

    args = parser.parse_args()

    run_visualizations(load_eda_config(args.config))


if __name__ == "__main__":
    main()
