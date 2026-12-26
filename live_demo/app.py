"""Streamlit visitor-driven live recommendation demo."""

import os
import sys
from pathlib import Path

import streamlit as st

# Streamlit executes this entrypoint from its directory in Community Cloud.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_demo.engine import LiveEngine

st.set_page_config(page_title="RecommendIQ | Live", page_icon="🎬", layout="wide")


@st.cache_resource(show_spinner="Loading the frozen models…")
def load_engine(directory, pin):
    return LiveEngine.open(directory, pin)


st.title("RecommendIQ")
st.caption("Live movie recommendations · Prince Appiah, PhD in Data Science")
st.success(
    "Live inference: each request runs catalog retrieval, builds 64 features, "
    "and scores candidates with the frozen XGBoost ranker."
)
bundle = Path(
    os.getenv(
        "RECOMMENDIQ_LIVE_BUNDLE",
        str(ROOT / "models/serving/recommendiq_live_v1"),
    )
)
pin = os.getenv("RECOMMENDIQ_LIVE_SHA256")
if not pin:
    # Community Cloud environment configuration lives in per-app secrets.
    try:
        pin = st.secrets.get("RECOMMENDIQ_LIVE_SHA256")
    except FileNotFoundError:
        pin = None
if not pin:
    st.error("Missing verified live bundle configuration.")
    st.stop()
try:
    engine = load_engine(str(bundle), pin)
except (OSError, ValueError, RuntimeError, KeyError) as exc:
    st.error(f"Unable to initialize the verified model ({type(exc).__name__}).")
    st.stop()

choices = engine.options()
with st.sidebar:
    st.subheader("Explore recommendations")
    with st.form("profile"):
        favorites = st.multiselect(
            "Movies you like (optional)",
            options=list(choices),
            format_func=lambda movie: choices[movie],
            max_selections=12,
            help="Choose favorites to build an ephemeral hypothetical profile.",
        )
        k = st.slider("Movies to return", 5, 20, 10)
        submitted = st.form_submit_button("Generate recommendations", type="primary")
    st.caption("No account, real user ID, or saved rating history is required.")
    st.link_button("GitHub project", "https://github.com/princeappiah181/RecommendIQ")
    st.caption("Noncommercial demonstration · MovieLens 32M")

if submitted:
    st.session_state.pop("live_result", None)
    with st.spinner("Retrieving and ranking movies…"):
        try:
            st.session_state.live_result = engine.recommend(favorites, k)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            st.error(f"Inference failed ({type(exc).__name__}).")

recommendations, model = st.tabs(["Recommendations", "Model & evaluation"])
with recommendations:
    if "live_result" not in st.session_state:
        st.info(
            "Select some favorites, or leave the list empty "
            "for cold-start recommendations."
        )
    else:
        result, elapsed = st.session_state.live_result
        st.subheader(
            "Personalized recommendations"
            if result.retrieval_personalized
            else "Popularity retrieval + XGBoost reranking"
        )
        a, b, c = st.columns(3)
        a.metric("Movies returned", len(result.recommendations))
        b.metric("Candidates scored", result.candidate_count)
        c.metric("Live engine time", f"{elapsed:.1f} ms")
        st.caption("Single request wall time, excluding model loading and network.")
        st.dataframe(
            [
                {
                    "Rank": row.rank,
                    "Movie": row.title,
                    "Genres": row.genres.replace("|", " / "),
                    "Ranking score": round(row.score, 4),
                    "Retrieval rank": row.retrieval_rank,
                    "Rank movement": row.retrieval_rank - row.rank,
                }
                for row in result.recommendations
            ],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "The ranking score is a relative within-candidate score, not a probability."
        )
with model:
    a, b, c = st.columns(3)
    a.metric("Training interactions", f"{engine.manifest['training_rows']:,}")
    b.metric("Training catalog", f"{engine.manifest['training_catalog_movies']:,}")
    c.metric("Predictors", "64")
    st.markdown(
        "**Retrieval:** SVD dot product, cosine similarity, and popularity fusion."
    )
    st.markdown(
        "**Ranking:** 75% retrieval rank percentile + 25% XGBoost rank percentile."
    )
    st.caption(
        "Visitor selections are treated as hypothetical 5-star preferences at the "
        "frozen training cutoff. Item-factor fold-in is an extension for new "
        "profiles; the original held-out benchmark does not evaluate this adapter."
    )
    st.markdown(
        "Dataset: [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/). "
        "F. Maxwell Harper and Joseph A. Konstan (2015), "
        "[The MovieLens Datasets: History and Context]"
        "(https://doi.org/10.1145/2827872). "
        "No endorsement by GroupLens or the University of Minnesota is implied."
    )
