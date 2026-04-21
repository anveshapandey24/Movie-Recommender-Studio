from recommender.data import find_movie_index, load_movies
from recommender.evaluation import evaluate_recommenders
from recommender.models import (
    build_content_model,
    build_genre_features,
    build_item_cf_model,
    compute_similarity,
    recommend,
)
from recommender.ui import run_app

__all__ = [
    "build_content_model",
    "build_genre_features",
    "build_item_cf_model",
    "compute_similarity",
    "evaluate_recommenders",
    "find_movie_index",
    "load_movies",
    "recommend",
    "run_app",
]


if __name__ == "__main__":
    run_app()
