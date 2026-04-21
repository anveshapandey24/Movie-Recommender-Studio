from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from recommender.models import COLLABORATIVE_MODE, CONTENT_MODE, recommend


def _hit_rate_at_k(
    movies_df: pd.DataFrame,
    train_df: pd.DataFrame,
    heldout_df: pd.DataFrame,
    build_model: Callable[[pd.DataFrame], object],
    mode: str,
    top_k: int,
    sample_size: int,
) -> float:
    sampled = heldout_df.head(sample_size)
    if sampled.empty:
        return 0.0

    model = build_model(train_df)
    movie_lookup = movies_df.set_index("movieId")["title"].to_dict()

    hits = 0
    attempts = 0
    for _, row in sampled.iterrows():
        anchor_title = movie_lookup.get(int(row["movieId"]))
        if not anchor_title:
            continue
        attempts += 1
        try:
            results = recommend(anchor_title, movies_df, model, top_k=top_k, mode=mode)
        except LookupError:
            continue

        recommended_ids = {result["movieId"] for result in results}
        user_positive_movies = set(
            heldout_df[
                (heldout_df["userId"] == row["userId"]) & (heldout_df["rating"] >= 4.0)
            ]["movieId"].astype(int)
        )
        if user_positive_movies.intersection(recommended_ids):
            hits += 1

    return round(hits / attempts, 3) if attempts else 0.0


def evaluate_recommenders(
    movies_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    build_content_model,
    build_cf_model,
    top_k: int = 5,
    sample_size: int = 200,
) -> dict[str, dict[str, float]]:
    sorted_ratings = ratings_df.sort_values(["userId", "timestamp"]).reset_index(drop=True)
    holdout_mask = sorted_ratings.groupby("userId").cumcount(ascending=False) == 0
    heldout_df = sorted_ratings[holdout_mask].copy()
    train_df = sorted_ratings[~holdout_mask].copy()

    popularity = (
        train_df.groupby("movieId")
        .agg(avg_rating=("rating", "mean"), rating_count=("rating", "count"))
        .reset_index()
    )
    coverage_count = int(popularity["movieId"].nunique())
    average_rating = round(float(train_df["rating"].mean()), 3) if not train_df.empty else 0.0

    content_metrics = {
        "hit_rate_at_5": _hit_rate_at_k(
            movies_df,
            train_df,
            heldout_df,
            lambda _: build_content_model(movies_df),
            CONTENT_MODE,
            top_k,
            sample_size,
        ),
        "catalog_coverage": round(coverage_count / max(len(movies_df), 1), 3),
        "train_avg_rating": average_rating,
    }

    collaborative_metrics = {
        "hit_rate_at_5": _hit_rate_at_k(
            movies_df,
            train_df,
            heldout_df,
            lambda frame: build_cf_model(movies_df, frame),
            COLLABORATIVE_MODE,
            top_k,
            sample_size,
        ),
        "catalog_coverage": round(coverage_count / max(len(movies_df), 1), 3),
        "train_avg_rating": average_rating,
    }

    return {
        CONTENT_MODE: content_metrics,
        COLLABORATIVE_MODE: collaborative_metrics,
    }
