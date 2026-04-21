from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from recommender.data import find_movie_index, parse_genres

CONTENT_MODE = "content"
COLLABORATIVE_MODE = "collaborative"


def build_genre_features(movies_df: pd.DataFrame):
    vectorizer = CountVectorizer(tokenizer=lambda value: value.split("|"), token_pattern=None)
    genre_matrix = vectorizer.fit_transform(movies_df["genres"].fillna(""))
    return vectorizer, genre_matrix


def compute_similarity(feature_matrix):
    return cosine_similarity(feature_matrix)


def build_content_model(movies_df: pd.DataFrame) -> dict[str, Any]:
    vectorizer, genre_matrix = build_genre_features(movies_df)
    similarity_matrix = compute_similarity(genre_matrix)
    return {
        "mode": CONTENT_MODE,
        "vectorizer": vectorizer,
        "feature_matrix": genre_matrix,
        "similarity": similarity_matrix,
    }


def build_item_cf_model(
    movies_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    min_ratings_per_movie: int = 20,
) -> dict[str, Any]:
    filtered_ratings = ratings_df.groupby("movieId").filter(lambda frame: len(frame) >= min_ratings_per_movie)

    if filtered_ratings.empty:
        return {
            "mode": COLLABORATIVE_MODE,
            "similarity": pd.DataFrame(),
            "rating_counts": pd.Series(dtype="int64"),
            "rating_means": pd.Series(dtype="float64"),
        }

    user_item = filtered_ratings.pivot_table(
        index="userId",
        columns="movieId",
        values="rating",
        fill_value=0.0,
    )
    similarity = cosine_similarity(user_item.T)
    movie_ids = user_item.columns.tolist()
    similarity_df = pd.DataFrame(similarity, index=movie_ids, columns=movie_ids)

    movie_stats = filtered_ratings.groupby("movieId")["rating"].agg(["count", "mean"])
    return {
        "mode": COLLABORATIVE_MODE,
        "similarity": similarity_df,
        "rating_counts": movie_stats["count"],
        "rating_means": movie_stats["mean"],
    }


def _recommend_content(
    movie_title: str,
    movies_df: pd.DataFrame,
    similarity_matrix,
    top_k: int,
) -> list[dict[str, Any]]:
    movie_index, error_message = find_movie_index(movie_title, movies_df)
    if movie_index is None:
        raise LookupError(error_message)

    selected_genres = parse_genres(movies_df.iloc[movie_index]["genres"])
    similarity_scores = list(enumerate(similarity_matrix[movie_index]))
    ranked_scores = sorted(similarity_scores, key=lambda item: item[1], reverse=True)

    recommendations: list[dict[str, Any]] = []
    for candidate_index, score in ranked_scores:
        if candidate_index == movie_index:
            continue

        candidate_row = movies_df.iloc[candidate_index]
        candidate_genres = parse_genres(candidate_row["genres"])
        matched_genres = sorted(selected_genres.intersection(candidate_genres))
        explanation = (
            f"Shared genres: {', '.join(matched_genres)}"
            if matched_genres
            else "Recommended from broader genre proximity."
        )

        recommendations.append(
            {
                "movieId": int(candidate_row["movieId"]),
                "title": candidate_row["title"],
                "genres": candidate_row["genres"] or "No genres listed",
                "score": float(score),
                "similarity_score": float(score),
                "matched_genres": matched_genres,
                "explanation": explanation,
                "mode": CONTENT_MODE,
            }
        )

        if len(recommendations) >= top_k:
            break

    return recommendations


def _recommend_collaborative(
    movie_title: str,
    movies_df: pd.DataFrame,
    similarity_df: pd.DataFrame,
    rating_counts: pd.Series,
    rating_means: pd.Series,
    top_k: int,
) -> list[dict[str, Any]]:
    movie_index, error_message = find_movie_index(movie_title, movies_df)
    if movie_index is None:
        raise LookupError(error_message)

    movie_row = movies_df.iloc[movie_index]
    movie_id = int(movie_row["movieId"])

    if similarity_df.empty or movie_id not in similarity_df.index:
        raise LookupError("Not enough rating data is available for collaborative recommendations on this movie yet.")

    scored_neighbors = similarity_df.loc[movie_id].sort_values(ascending=False)
    recommendations: list[dict[str, Any]] = []

    for candidate_movie_id, score in scored_neighbors.items():
        if int(candidate_movie_id) == movie_id:
            continue

        match_rows = movies_df[movies_df["movieId"] == int(candidate_movie_id)]
        if match_rows.empty:
            continue

        candidate_row = match_rows.iloc[0]
        rating_count = int(rating_counts.get(candidate_movie_id, 0))
        rating_mean = float(rating_means.get(candidate_movie_id, 0.0))
        explanation = f"Users who rated this also rated it highly ({rating_mean:.2f}/5 from {rating_count} ratings)."

        recommendations.append(
            {
                "movieId": int(candidate_movie_id),
                "title": candidate_row["title"],
                "genres": candidate_row["genres"] or "No genres listed",
                "score": float(score),
                "similarity_score": float(score),
                "matched_genres": [],
                "rating_count": rating_count,
                "average_rating": rating_mean,
                "explanation": explanation,
                "mode": COLLABORATIVE_MODE,
            }
        )

        if len(recommendations) >= top_k:
            break

    if not recommendations:
        raise LookupError("Not enough neighboring movies were found for collaborative recommendations.")

    return recommendations


def recommend(
    movie_title: str,
    movies_df: pd.DataFrame,
    model,
    top_k: int = 5,
    mode: str = CONTENT_MODE,
) -> list[dict[str, Any]]:
    resolved_mode = mode or model.get("mode", CONTENT_MODE)

    if resolved_mode == CONTENT_MODE:
        similarity_matrix = model["similarity"] if isinstance(model, dict) else model
        return _recommend_content(movie_title, movies_df, similarity_matrix, top_k)

    if resolved_mode == COLLABORATIVE_MODE:
        return _recommend_collaborative(
            movie_title,
            movies_df,
            model["similarity"],
            model["rating_counts"],
            model["rating_means"],
            top_k,
        )

    raise ValueError(f"Unsupported recommendation mode: {resolved_mode}")
