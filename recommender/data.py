from __future__ import annotations

from difflib import get_close_matches
from pathlib import Path
from typing import Any

import pandas as pd

MOVIES_REQUIRED_COLUMNS = {"movieId", "title", "genres"}
RATINGS_REQUIRED_COLUMNS = {"userId", "movieId", "rating", "timestamp"}


def normalize_genres(raw_genres: Any) -> str:
    if pd.isna(raw_genres):
        return ""

    genres = str(raw_genres).strip()
    if not genres or genres == "(no genres listed)":
        return ""

    cleaned = [genre.strip() for genre in genres.split("|") if genre.strip()]
    return "|".join(cleaned)


def parse_genres(raw_genres: Any) -> set[str]:
    normalized = normalize_genres(raw_genres)
    if not normalized:
        return set()
    return {genre for genre in normalized.split("|") if genre}


def load_movies(path: str | Path) -> pd.DataFrame:
    movies = pd.read_csv(path)
    missing_columns = MOVIES_REQUIRED_COLUMNS.difference(movies.columns)
    if missing_columns:
        missing_list = ", ".join(sorted(missing_columns))
        raise ValueError(f"movies.csv is missing required columns: {missing_list}")

    prepared = movies.copy()
    prepared["movieId"] = prepared["movieId"].astype(int)
    prepared["title"] = prepared["title"].fillna("").astype(str).str.strip()
    prepared["genres"] = prepared["genres"].apply(normalize_genres)
    prepared = prepared[prepared["title"] != ""].reset_index(drop=True)
    return prepared


def load_ratings(path: str | Path) -> pd.DataFrame:
    ratings = pd.read_csv(path)
    missing_columns = RATINGS_REQUIRED_COLUMNS.difference(ratings.columns)
    if missing_columns:
        missing_list = ", ".join(sorted(missing_columns))
        raise ValueError(f"ratings.csv is missing required columns: {missing_list}")

    prepared = ratings.copy()
    prepared["userId"] = prepared["userId"].astype(int)
    prepared["movieId"] = prepared["movieId"].astype(int)
    prepared["rating"] = prepared["rating"].astype(float)
    prepared["timestamp"] = prepared["timestamp"].astype(int)
    return prepared


def find_movie_index(movie_query: str, movies_df: pd.DataFrame) -> tuple[int | None, str | None]:
    if not movie_query or not movie_query.strip():
        return None, "Enter a movie title or choose one from the dropdown."

    query = movie_query.strip()
    titles = movies_df["title"]

    exact_matches = titles[titles == query]
    if not exact_matches.empty:
        return int(exact_matches.index[0]), None

    lowered = titles.str.casefold()
    lowered_query = query.casefold()

    case_insensitive_matches = titles[lowered == lowered_query]
    if not case_insensitive_matches.empty:
        return int(case_insensitive_matches.index[0]), None

    contains_matches = titles[lowered.str.contains(lowered_query, regex=False)]
    if not contains_matches.empty:
        return int(contains_matches.index[0]), None

    close_matches = get_close_matches(query, titles.tolist(), n=1, cutoff=0.75)
    if close_matches:
        close_match = close_matches[0]
        close_match_index = int(titles[titles == close_match].index[0])
        return close_match_index, None

    return None, f'No movie matched "{query}". Try the dropdown or refine your search.'
