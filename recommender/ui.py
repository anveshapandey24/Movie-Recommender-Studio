from __future__ import annotations

from pathlib import Path

try:
    import streamlit as st
except ImportError:  # pragma: no cover
    st = None

from recommender.data import find_movie_index, load_movies, load_ratings
from recommender.evaluation import evaluate_recommenders
from recommender.models import (
    COLLABORATIVE_MODE,
    CONTENT_MODE,
    build_content_model,
    build_item_cf_model,
    recommend,
)

DATA_FILE = Path("movies.csv")
RATINGS_FILE = Path("ratings.csv")
RECOMMENDATION_COUNT = 5


def _noop_cache(*_args, **_kwargs):
    def decorator(func):
        return func

    return decorator


cache_data = st.cache_data if st is not None else _noop_cache
cache_resource = st.cache_resource if st is not None else _noop_cache


@cache_data(show_spinner=False)
def load_movie_data(path: str) -> object:
    return load_movies(path)


@cache_data(show_spinner=False)
def load_rating_data(path: str) -> object:
    return load_ratings(path)


@cache_resource(show_spinner=False)
def load_models(movie_path: str, ratings_path: str):
    movies_df = load_movie_data(movie_path)
    ratings_df = load_rating_data(ratings_path)
    content_model = build_content_model(movies_df)
    collaborative_model = build_item_cf_model(movies_df, ratings_df)
    evaluation = evaluate_recommenders(
        movies_df,
        ratings_df,
        build_content_model=build_content_model,
        build_cf_model=build_item_cf_model,
    )
    return movies_df, ratings_df, content_model, collaborative_model, evaluation


def render_recommendation_card(recommendation: dict[str, object]) -> None:
    score_label = "Similarity Score" if recommendation["mode"] == CONTENT_MODE else "Affinity Score"
    meta_badges = ""

    if recommendation["mode"] == CONTENT_MODE:
        matched = recommendation.get("matched_genres", [])
        if matched:
            meta_badges = "".join(f'<span class="pill">{genre}</span>' for genre in matched[:4])
    else:
        meta_badges = (
            f'<span class="pill pill-accent">{recommendation.get("average_rating", 0.0):.2f}/5 Avg Rating</span>'
            f'<span class="pill">{recommendation.get("rating_count", 0)} Ratings</span>'
        )

    st.markdown(
        f"""
        <div class="recommendation-card">
            <div class="card-topline">
                <div class="eyebrow">{recommendation["mode"].title()} Recommendation</div>
                <div class="score-badge">{recommendation["score"]:.3f}</div>
            </div>
            <h3>{recommendation["title"]}</h3>
            <p class="genre-line">{recommendation["genres"]}</p>
            <div class="pill-row">{meta_badges}</div>
            <div class="detail-grid">
                <div class="detail-block">
                    <span class="detail-label">{score_label}</span>
                    <span class="detail-value">{recommendation["score"]:.3f}</span>
                </div>
                <div class="detail-block">
                    <span class="detail-label">Recommendation Reason</span>
                    <span class="detail-copy">{recommendation["explanation"]}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(212, 115, 55, 0.20), transparent 28%),
                radial-gradient(circle at top right, rgba(23, 42, 69, 0.16), transparent 30%),
                linear-gradient(180deg, #f6efe6 0%, #f2f0eb 52%, #ece7dd 100%);
            color: #1f2933;
        }
        [data-testid="stSidebar"] {
            background: rgba(255, 250, 244, 0.92);
            border-right: 1px solid rgba(16, 42, 67, 0.08);
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
        .hero {
            padding: 1.65rem 1.8rem;
            border-radius: 26px;
            background: linear-gradient(135deg, rgba(255, 252, 248, 0.97), rgba(248, 242, 235, 0.84));
            border: 1px solid rgba(29, 53, 87, 0.10);
            box-shadow: 0 18px 40px rgba(29, 53, 87, 0.08);
            margin-bottom: 1.2rem;
            position: relative;
            overflow: hidden;
        }
        .hero::after {
            content: "";
            position: absolute;
            width: 240px;
            height: 240px;
            right: -60px;
            top: -95px;
            background: radial-gradient(circle, rgba(212, 115, 55, 0.14), transparent 68%);
        }
        .hero-kicker {
            margin-bottom: 0.6rem;
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: #c05621;
            font-weight: 700;
            position: relative;
            z-index: 1;
        }
        .hero h1 {
            margin: 0;
            max-width: 720px;
            font-size: 2.5rem;
            letter-spacing: -0.03em;
            color: #102a43;
            position: relative;
            z-index: 1;
        }
        .hero p {
            margin-top: 0.7rem;
            margin-bottom: 0;
            max-width: 760px;
            font-size: 1rem;
            line-height: 1.65;
            color: #334e68;
            position: relative;
            z-index: 1;
        }
        .metric-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.8rem;
            margin: 1rem 0 1.4rem;
        }
        .metric-card {
            padding: 1rem 1.05rem;
            border-radius: 20px;
            background: rgba(255, 255, 255, 0.82);
            border: 1px solid rgba(16, 42, 67, 0.08);
            box-shadow: 0 10px 24px rgba(16, 42, 67, 0.05);
        }
        .metric-card .label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #7b8794;
        }
        .metric-card .value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #102a43;
        }
        .section-shell {
            padding: 1.15rem 1.15rem 0.55rem;
            border-radius: 22px;
            background: rgba(255, 255, 255, 0.74);
            border: 1px solid rgba(16, 42, 67, 0.07);
            box-shadow: 0 12px 28px rgba(16, 42, 67, 0.05);
        }
        .recommendation-card {
            padding: 1rem 1.1rem 1.1rem;
            border-radius: 22px;
            background: rgba(255, 255, 255, 0.90);
            border: 1px solid rgba(16, 42, 67, 0.08);
            box-shadow: 0 12px 26px rgba(16, 42, 67, 0.06);
            margin-bottom: 1rem;
        }
        .card-topline {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            align-items: center;
        }
        .eyebrow {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #cc5a2e;
            font-weight: 700;
        }
        .score-badge {
            min-width: 74px;
            text-align: center;
            padding: 0.35rem 0.65rem;
            border-radius: 999px;
            background: #102a43;
            color: #fffaf2;
            font-size: 0.88rem;
            font-weight: 700;
        }
        .recommendation-card h3 {
            margin: 0.35rem 0 0.4rem;
            color: #102a43;
            font-size: 1.2rem;
        }
        .genre-line {
            margin-bottom: 0.8rem;
            color: #52606d;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.9rem;
            min-height: 1rem;
        }
        .pill {
            padding: 0.28rem 0.62rem;
            border-radius: 999px;
            background: #eef2f6;
            color: #243b53;
            font-size: 0.82rem;
            border: 1px solid rgba(36, 59, 83, 0.08);
        }
        .pill-accent {
            background: #fff0e6;
            color: #b44d12;
        }
        .detail-grid {
            display: grid;
            grid-template-columns: 140px 1fr;
            gap: 0.9rem;
            align-items: start;
        }
        .detail-block {
            display: flex;
            flex-direction: column;
            gap: 0.2rem;
        }
        .detail-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #7b8794;
            font-weight: 700;
        }
        .detail-value {
            font-size: 1rem;
            color: #102a43;
            font-weight: 700;
        }
        .detail-copy {
            color: #334e68;
            line-height: 1.5;
        }
        .snapshot-card {
            padding: 1rem 1rem 0.4rem;
            border-radius: 20px;
            background: rgba(255, 255, 255, 0.86);
            border: 1px solid rgba(16, 42, 67, 0.08);
            margin-bottom: 0.95rem;
        }
        .snapshot-title {
            margin-bottom: 0.75rem;
            color: #102a43;
            font-weight: 700;
        }
        .snapshot-row {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            padding: 0.45rem 0;
            border-top: 1px solid rgba(16, 42, 67, 0.06);
        }
        .snapshot-row:first-of-type {
            border-top: none;
            padding-top: 0;
        }
        .snapshot-key {
            color: #52606d;
        }
        .snapshot-value {
            color: #102a43;
            font-weight: 700;
        }
        @media (max-width: 900px) {
            .metric-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .detail-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def run_app() -> None:
    if st is None:
        raise RuntimeError("Streamlit is not installed. Run `pip install -r requirements.txt` first.")

    st.set_page_config(page_title="Movie Recommender Studio", page_icon="🎬", layout="wide")
    _inject_styles()

    st.markdown(
        """
        <section class="hero">
            <div class="hero-kicker">MovieLens 1M Recommender Project</div>
            <h1>Movie Recommender Studio</h1>
            <p>
                Explore a polished movie recommendation demo built on MovieLens 1M.
                Compare genre-driven discovery against collaborative filtering and inspect the signals
                behind each recommendation in a cleaner, portfolio-ready interface.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    if not DATA_FILE.exists() or not RATINGS_FILE.exists():
        st.error("Both `movies.csv` and `ratings.csv` must exist in the project root before running the app.")
        return

    try:
        movies_df, ratings_df, content_model, collaborative_model, evaluation = load_models(
            str(DATA_FILE),
            str(RATINGS_FILE),
        )
    except Exception as exc:
        st.error(f"Unable to prepare the recommender data: {exc}")
        return

    movie_titles = movies_df["title"].tolist()
    if not movie_titles:
        st.warning("The dataset loaded, but it does not contain any usable movie titles.")
        return

    metrics = [
        ("Movies", f"{len(movies_df):,}"),
        ("Ratings", f"{len(ratings_df):,}"),
        ("Users", f"{ratings_df['userId'].nunique():,}"),
        ("Modes", "2"),
    ]
    st.markdown(
        '<div class="metric-strip">'
        + "".join(
            f'<div class="metric-card"><div class="label">{label}</div><div class="value">{value}</div></div>'
            for label, value in metrics
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Explore Recommendations")
        mode_label = st.radio(
            "Recommendation mode",
            options=["Content-Based", "Collaborative Filtering"],
        )
        selected_mode = CONTENT_MODE if mode_label == "Content-Based" else COLLABORATIVE_MODE
        searched_movie = st.text_input("Search for a movie", placeholder="Try: The Matrix")
        selected_movie = st.selectbox("Or browse the catalog", options=movie_titles, index=0)
        recommendation_count = st.slider("Number of recommendations", min_value=3, max_value=10, value=5)
        generate_clicked = st.button("Generate Recommendations", type="primary", use_container_width=True)
        st.markdown("---")
        st.caption("Content-Based uses genres. Collaborative Filtering uses user rating behavior.")

    left_col, right_col = st.columns([1.45, 0.9], gap="large")

    with left_col:
        st.markdown('<div class="section-shell">', unsafe_allow_html=True)
        st.subheader("Recommendation Results")
        st.caption(
            "Choose a mode and movie from the sidebar to generate a ranked list of similar titles with transparent recommendation reasoning."
        )

        if generate_clicked:
            chosen_movie = searched_movie.strip() or selected_movie
            movie_index, error_message = find_movie_index(chosen_movie, movies_df)

            if movie_index is None:
                st.warning(error_message)
            else:
                resolved_movie = movies_df.iloc[movie_index]["title"]
                active_model = content_model if selected_mode == CONTENT_MODE else collaborative_model

                if searched_movie.strip() and resolved_movie != searched_movie.strip():
                    st.info(f'Showing results for "{resolved_movie}".')

                try:
                    recommendations = recommend(
                        resolved_movie,
                        movies_df,
                        active_model,
                        top_k=recommendation_count,
                        mode=selected_mode,
                    )
                except LookupError as exc:
                    st.warning(str(exc))
                else:
                    st.markdown(f"### Because you picked: {resolved_movie}")
                    st.caption(
                        f"Mode: {'Content-Based' if selected_mode == CONTENT_MODE else 'Collaborative Filtering'}"
                    )
                    for recommendation in recommendations:
                        render_recommendation_card(recommendation)
        else:
            st.info("Nothing selected yet. Use the sidebar to choose a recommender mode and a movie.")

        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="section-shell">', unsafe_allow_html=True)
        st.subheader("Model Snapshot")
        content_metrics = evaluation[CONTENT_MODE]
        collaborative_metrics = evaluation[COLLABORATIVE_MODE]

        st.markdown(
            f"""
            <div class="snapshot-card">
                <div class="snapshot-title">Content-Based</div>
                <div class="snapshot-row"><span class="snapshot-key">Hit Rate@5</span><span class="snapshot-value">{content_metrics["hit_rate_at_5"]}</span></div>
                <div class="snapshot-row"><span class="snapshot-key">Catalog Coverage</span><span class="snapshot-value">{content_metrics["catalog_coverage"]}</span></div>
                <div class="snapshot-row"><span class="snapshot-key">Train Avg Rating</span><span class="snapshot-value">{content_metrics["train_avg_rating"]}</span></div>
            </div>

            <div class="snapshot-card">
                <div class="snapshot-title">Collaborative Filtering</div>
                <div class="snapshot-row"><span class="snapshot-key">Hit Rate@5</span><span class="snapshot-value">{collaborative_metrics["hit_rate_at_5"]}</span></div>
                <div class="snapshot-row"><span class="snapshot-key">Catalog Coverage</span><span class="snapshot-value">{collaborative_metrics["catalog_coverage"]}</span></div>
                <div class="snapshot-row"><span class="snapshot-key">Train Avg Rating</span><span class="snapshot-value">{collaborative_metrics["train_avg_rating"]}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "Offline metrics are lightweight and deterministic, intended for project storytelling rather than research claims."
        )
        st.markdown("</div>", unsafe_allow_html=True)
