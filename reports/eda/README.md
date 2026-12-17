# RecommendIQ — Exploratory Data Analysis

## Dataset Overview

- Dataset: MovieLens 32M
- Ratings: 32,000,204
- Users: 200,948
- Movies: 87,585
- Rating period: January 1995 – October 2023
- Mean rating: 3.5404
- Interaction sparsity: 99.8182%

## Key Findings

### Preference Distribution

A rating threshold of 4.0 produces an approximately
balanced binary preference target:

- Positive preferences: 49.81%
- Negative observed preferences: 50.19%

Unobserved interactions are not treated as explicit
negative preferences.

### Popularity Bias

- The top 1% of movies receive 55.76% of all ratings.
- The top 5% receive 89.10%.
- The top 10% receive 95.94%.
- The top 20% receive 98.64%.

These findings motivate evaluating catalog coverage,
novelty, diversity and popularity bias alongside
traditional recommendation accuracy metrics.

### Limited Interaction History

- 5,404 users have exactly 20 ratings.
- 3,153 movies have no ratings.
- 53,911 movies have between 1 and 10 ratings.
- Approximately 65.15% of movies have at most 10 ratings.

These findings motivate combining collaborative
filtering with content-based recommendations.

### Content Metadata

- Total tags: 2,000,072
- Unique normalized tags: 131,646
- Movie tag coverage: 58.60%

Genre, title, release-year and historically available
tag information will support content-based modeling.

## Modeling Implications

The proposed recommendation system will combine:

1. Popularity-based recommendations.
2. Collaborative filtering.
3. Content-based filtering.
4. Machine learning candidate ranking.
5. Diversity-aware reranking.

## Methodological Considerations

The full dataset was used for descriptive analysis only.
All predictive features and model parameters must be
derived from information available before the relevant
prediction cutoff.

Cold-start evaluation will be defined relative to
training-period interaction availability.

## Pipeline Performance

- EDA execution time: 23.20 seconds.
- Statistical tables generated: 11.
- Visualizations generated: 8.
- Unit tests passed: 41.

The pipeline uses DuckDB for resource-efficient
analytical processing and Pandas for aggregated results.


## Exploratory Data Visualizations

### Rating Distribution

![Rating Distribution](figures/01_rating_distribution.png)

### Preference Class Distribution

![Target Distribution](figures/02_target_distribution.png)

### User Activity

![User Activity](figures/03_user_activity.png)

### Movie Popularity

![Movie Popularity](figures/04_movie_popularity.png)

### Most-Rated Movies

![Top Movies](figures/05_top_movies.png)

### Temporal Rating Patterns

![Monthly Activity](figures/06_monthly_activity.png)

### Genre Popularity

![Genre Popularity](figures/07_genre_popularity.png)

### Popularity Concentration

![Popularity Concentration](figures/08_popularity_concentration.png)


