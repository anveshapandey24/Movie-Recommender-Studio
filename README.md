# Movie Recommender Studio

A resume-ready movie recommendation project built with Streamlit, pandas, and scikit-learn on the MovieLens 1M dataset. The app compares a metadata-driven content model against an item-item collaborative filtering model so you can explain both the product experience and the recommendation-system tradeoffs in interviews.

## Why This Project Stands Out

- compares two recommendation strategies in one app: content-based filtering and item-item collaborative filtering
- uses the MovieLens 1M dataset with 1,000,209 ratings, 3,883 movies, and 6,040 users
- includes lightweight offline evaluation to support project claims with reproducible metrics
- separates data loading, model building, evaluation, and UI so the codebase feels engineered instead of notebook-like
- provides recommendation explanations to make the output easier to trust and discuss

## Project Architecture

- `app.py` keeps the public entrypoint simple
- `recommender/data.py` handles MovieLens parsing, normalization, and search
- `recommender/models.py` contains the content-based and collaborative filtering recommenders
- `recommender/evaluation.py` runs deterministic offline evaluation
- `recommender/ui.py` renders the Streamlit experience
- `tests/test_app.py` covers core recommendation behavior

## Recommendation Modes

### 1. Content-Based Filtering

The baseline model vectorizes each movie's genres and uses cosine similarity to recommend titles with similar metadata.

What it shows well:

- feature engineering from categorical text
- vectorization with `CountVectorizer`
- similarity search using cosine similarity
- interpretable recommendation explanations via shared genres

### 2. Item-Item Collaborative Filtering

The stronger model uses `ratings.csv` to learn similarity between movies from user behavior. Movies with enough rating activity are embedded through their user-rating patterns, then ranked by item-item cosine similarity.

What it shows well:

- working with sparse user-item interaction data
- recommender-system thinking beyond metadata only
- practical handling of data sparsity with minimum-rating thresholds
- explaining user-behavior-driven recommendations

## Offline Evaluation

The project includes a simple deterministic offline evaluation that holds out the latest interaction per user and reports small, interview-friendly metrics such as:

- Hit Rate@5
- catalog coverage
- average training-set rating

These metrics are intentionally lightweight. They are meant to support project storytelling and method comparison, not to claim research-grade benchmarking.

## Dataset Notes

This project expects local `movies.csv` and `ratings.csv` files derived from MovieLens 1M.

Required columns:

- `movies.csv`: `movieId`, `title`, `genres`
- `ratings.csv`: `userId`, `movieId`, `rating`, `timestamp`

Do not commit or redistribute the raw dataset if your use case conflicts with MovieLens licensing. The repository should document how to prepare the files locally instead.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Testing

```bash
python -m unittest discover -s tests -v
```

## Suggested GitHub Enhancements

- add screenshots or a short demo GIF of the Streamlit app
- add a repository description and topics such as `streamlit`, `recommender-system`, `machine-learning`, and `pandas`
- add a pinned project card if you want this to be one of your headline portfolio pieces

## Resume Bullets

- Built a movie recommendation application on the MovieLens 1M dataset using Streamlit, pandas, and scikit-learn, supporting 3,883 movies and over 1 million user ratings.
- Implemented and compared content-based filtering and item-item collaborative filtering to generate top-k movie recommendations from genre metadata and user rating behavior.
- Structured the project into modular data, modeling, evaluation, and UI layers, and added deterministic offline metrics to make recommendation quality easier to validate and explain.

## Interview Talking Points

- Why content-based filtering is a strong baseline and where it breaks down
- Why collaborative filtering improves recommendations when user-behavior data is available
- How sparsity affects recommender systems and why minimum-rating thresholds matter
- Why evaluation for recommenders is different from standard classification metrics
- How product explanation improves trust in recommendation interfaces

## Future Work

- add a hybrid recommender that blends content similarity with collaborative signals
- deploy a public demo
- add posters and richer movie metadata
- support personalized recommendations for a selected user profile
