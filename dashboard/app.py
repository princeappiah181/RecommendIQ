"""RecommendIQ local Streamlit explorer — API-only frontend."""

import streamlit as st

from api.schemas import CANDIDATE_BUDGET, MAX_USER_ID
from dashboard.client import DashboardError, DashboardSettings, RecommendIQClient
from dashboard.presentation import (
    CUSTOM_USER,
    DEMO_USERS,
    cohort_label,
    recommendation_table,
    utc_label,
)

st.set_page_config(
    page_title="RecommendIQ | Recommendation Explorer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

RESULT_KEY = "recommendiq_last_result"


def show_model(model):
    st.subheader("Serving model")
    a, b, c = st.columns(3)
    a.metric("Training interactions", f"{model.training_rows:,}")
    b.metric("Training catalog", f"{model.training_catalog_movies:,}")
    c.metric("Predictors", model.predictor_count)
    st.caption(f"Frozen query time · {utc_label(model.query_timestamp)}")
    st.markdown("**Retrieval and ranking**")
    st.text("Collaborative retrieval + popularity + cosine fusion")
    weights = st.columns(2)
    weights[0].metric("Retrieval weight", f"{model.retrieval_weight:.0%}")
    weights[1].metric("Ranker weight", f"{model.ranker_weight:.0%}")
    st.caption("Final scores combine retrieval order and the frozen XGBoost ranker.")
    with st.expander("Model contract and provenance"):
        st.json(model.model_dump())


def show_results(timed):
    result = timed.response
    st.subheader(f"Recommendations for user {result.user_id:,}")
    st.caption(cohort_label(result))
    metrics = st.columns(4)
    metrics[0].metric("Movies returned", result.returned_count)
    metrics[1].metric("Candidates considered", result.candidate_count)
    metrics[2].metric("API round trip", f"{timed.http_ms:.1f} ms")
    metrics[3].metric("Engine time", f"{result.inference_ms:.1f} ms")
    st.caption(
        "One local request; API time includes response parsing. Not a load benchmark."
    )
    if not result.recommendations:
        st.info("No eligible recommendations were returned for this request.")
        return

    best = result.recommendations[0]
    with st.container(border=True):
        st.caption("TOP RECOMMENDATION")
        st.text(best.title)
        st.caption(best.genres.replace("|", " / "))
        st.metric("Ranking score", f"{best.score:.4f}")
    table = recommendation_table(result.recommendations)
    st.subheader("Ranked movies")
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Rank": st.column_config.NumberColumn(format="%d", width="small"),
            "Movie": st.column_config.TextColumn(width="large"),
            "Score": st.column_config.NumberColumn(
                format="%.4f", min_value=0, max_value=1
            ),
            "Retrieval rank": st.column_config.NumberColumn(format="%d"),
            "Rank movement": st.column_config.NumberColumn(
                format="%+d",
                help="Retrieval rank minus final rank; positive means promoted.",
            ),
            "Movie ID": st.column_config.NumberColumn(format="%d"),
        },
    )
    st.caption(
        "Scores are relative ranking scores, not probabilities or predicted ratings."
    )
    st.subheader("Ranking score by position")
    st.bar_chart(table.head(30), x="Rank", y="Score", color="#147D77")
    st.caption(
        "Displays the first 30 results at most. The ranked table contains every returned movie."
    )
    with st.expander("Request details"):
        st.text(f"Request ID: {result.request_id}")
        st.text(f"Frozen timestamp: {utc_label(result.query_timestamp)}")
        st.text(f"Bundle version: {result.bundle_version}")
        st.text(f"Bundle SHA-256: {timed.bundle_sha256}")


def main():
    st.title("RecommendIQ")
    st.caption("Personalized movie discovery · frozen recommendation engine")

    with st.sidebar:
        st.header("Recommendation request")
        preset = st.selectbox("Example user", [*DEMO_USERS, CUSTOM_USER])
        with st.form("recommendation_query"):
            if preset == CUSTOM_USER:
                user_id = st.number_input(
                    "User ID", min_value=1, max_value=MAX_USER_ID, value=3799, step=1
                )
            else:
                user_id = DEMO_USERS[preset]
                st.caption(f"User ID: {user_id:,}")
            top_k = st.slider("Movies to return", 1, CANDIDATE_BUDGET, 10)
            submitted = st.form_submit_button("Get recommendations", type="primary")
        if st.button("Clear results"):
            st.session_state.pop(RESULT_KEY, None)
        st.divider()
        st.caption("Local demonstration using historical MovieLens user IDs.")
        st.caption(
            "No live profile updates, streaming availability, or model retraining."
        )

    try:
        settings = DashboardSettings.from_env()
    except ValueError:
        st.session_state.pop(RESULT_KEY, None)
        st.error(
            "Invalid local dashboard configuration. Set the trusted bundle SHA-256 "
            "and a loopback API URL before launching."
        )
        return

    try:
        with RecommendIQClient(settings) as client:
            model = client.verify_model()
            previous = st.session_state.get(RESULT_KEY)
            if (
                previous is not None
                and previous.bundle_sha256 != model.bundle_manifest_sha256
            ):
                st.session_state.pop(RESULT_KEY, None)
            if submitted:
                st.session_state.pop(RESULT_KEY, None)
                with st.spinner("Retrieving and ranking movies..."):
                    st.session_state[RESULT_KEY] = client.recommend(
                        int(user_id), int(top_k), model
                    )
    except DashboardError as exc:
        st.session_state.pop(RESULT_KEY, None)
        st.error(str(exc))
        st.button("Check service again")
        return

    st.success(f"Service ready · verified bundle v{model.bundle_version}")
    recommendations_tab, model_tab = st.tabs(["Recommendations", "Model information"])
    with recommendations_tab:
        timed = st.session_state.get(RESULT_KEY)
        if timed is None:
            st.info(
                "Choose an example user or enter a user ID, then request recommendations."
            )
        else:
            if timed.response.user_id != int(
                user_id
            ) or timed.response.requested_top_k != int(top_k):
                st.caption(
                    "Showing the last submitted request, not the current form selection."
                )
            show_results(timed)
    with model_tab:
        show_model(model)


if __name__ == "__main__":
    main()
