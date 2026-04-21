import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from app import (
    build_content_model,
    build_item_cf_model,
    evaluate_recommenders,
    find_movie_index,
    load_movies,
    recommend,
)


MOVIES_FIXTURE = """movieId,title,genres
1,Toy Story (1995),Adventure|Animation|Children|Comedy|Fantasy
2,Jumanji (1995),Adventure|Children|Fantasy
3,Grumpier Old Men (1995),Comedy|Romance
4,Waiting to Exhale (1995),Comedy|Drama|Romance
5,Father of the Bride Part II (1995),Comedy
6,Heat (1995),Action|Crime|Thriller
7,Sabrina (1995),Comedy|Romance
8,Tom and Huck (1995),Adventure|Children
9,Sudden Death (1995),Action
10,GoldenEye (1995),Action|Adventure|Thriller
"""

RATINGS_FIXTURE = """userId,movieId,rating,timestamp
1,1,5,978300760
1,2,4,978302109
1,10,4,978301968
2,1,5,978824291
2,2,5,978302039
2,8,4,978300719
3,1,4,978300275
3,2,4,978824268
3,10,5,978302281
4,6,5,978824268
4,9,4,978302268
4,10,4,978300719
5,3,4,978824195
5,4,4,978302039
5,7,5,978824351
6,3,5,978300055
6,4,4,978824195
6,5,4,978300719
7,1,4,978300172
7,8,5,978302281
7,2,4,978824291
"""


class MovieRecommendationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.movies_csv_path = Path(self.temp_dir.name) / "movies.csv"
        self.movies_csv_path.write_text(MOVIES_FIXTURE, encoding="utf-8")
        self.ratings_csv_path = Path(self.temp_dir.name) / "ratings.csv"
        self.ratings_csv_path.write_text(RATINGS_FIXTURE, encoding="utf-8")

        self.movies = load_movies(self.movies_csv_path)
        self.ratings = pd.read_csv(self.ratings_csv_path)
        self.content_model = build_content_model(self.movies)
        self.collaborative_model = build_item_cf_model(
            self.movies,
            self.ratings,
            min_ratings_per_movie=1,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_recommend_returns_five_other_movies(self):
        recommendations = recommend("Toy Story (1995)", self.movies, self.content_model, top_k=5)

        self.assertEqual(len(recommendations), 5)
        self.assertNotIn("Toy Story (1995)", [item["title"] for item in recommendations])

    def test_recommendations_are_sorted_by_similarity(self):
        recommendations = recommend("Toy Story (1995)", self.movies, self.content_model, top_k=5)
        scores = [item["score"] for item in recommendations]

        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_matched_genres_reflect_overlap(self):
        recommendations = recommend("Toy Story (1995)", self.movies, self.content_model, top_k=1)

        self.assertEqual(recommendations[0]["matched_genres"], ["Adventure", "Children", "Fantasy"])

    def test_find_movie_index_is_case_insensitive(self):
        movie_index, error_message = find_movie_index("toy story (1995)", self.movies)

        self.assertIsNone(error_message)
        self.assertEqual(self.movies.iloc[movie_index]["title"], "Toy Story (1995)")

    def test_unknown_movie_returns_helpful_message(self):
        movie_index, error_message = find_movie_index("Not A Real Movie", self.movies)

        self.assertIsNone(movie_index)
        self.assertIn("No movie matched", error_message)

    def test_collaborative_recommendations_return_neighbors(self):
        recommendations = recommend(
            "Toy Story (1995)",
            self.movies,
            self.collaborative_model,
            top_k=3,
            mode="collaborative",
        )

        self.assertEqual(len(recommendations), 3)
        self.assertTrue(all("average_rating" in item for item in recommendations))
        self.assertNotIn("Toy Story (1995)", [item["title"] for item in recommendations])

    def test_evaluation_returns_metrics_for_both_modes(self):
        metrics = evaluate_recommenders(
            self.movies,
            self.ratings,
            build_content_model=build_content_model,
            build_cf_model=lambda movies_df, ratings_df: build_item_cf_model(
                movies_df,
                ratings_df,
                min_ratings_per_movie=1,
            ),
            sample_size=5,
        )

        self.assertIn("content", metrics)
        self.assertIn("collaborative", metrics)
        self.assertIn("hit_rate_at_5", metrics["content"])


if __name__ == "__main__":
    unittest.main()
