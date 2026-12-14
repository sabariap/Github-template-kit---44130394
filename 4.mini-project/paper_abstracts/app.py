"""Streamlit interface for the Research Abstract Topic Classifier."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from modules.classifier import AIValidationError, DEFAULT_TOPICS, classify_papers
from modules.data_loader import DatasetError, load_dataset
from modules.groq_client import (
    GroqConfigurationError,
    GroqRequestError,
    get_api_key,
    get_model_name,
)
from modules.literature_survey import generate_literature_survey
from modules.summarizer import summarize_papers
from modules.visualizations import (
    papers_by_venue,
    papers_by_year,
    topic_distribution,
    topic_trends,
)

APP_ROOT = Path(__file__).resolve().parent
SAMPLE_DATASET = APP_ROOT / "data" / "paper_abstracts.csv"
NAVIGATION = [
    "Home Dashboard",
    "Upload Dataset",
    "Topic Classification",
    "Abstract Summarization",
    "Literature Survey",
    "Data Visualization",
    "Download Results",
]

st.set_page_config(
    page_title="Research Abstract Topic Classifier",
    page_icon="📚",
    layout="wide",
)
st.markdown(
    """
    <style>
    .stApp { background-color: #f5f8fc; }
    [data-testid="stSidebar"] { background-color: #eaf2fb; }
    .block-container { padding-top: 2rem; }
    h1, h2, h3 { color: #123b67; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #dce7f3; padding: 1rem;
        border-radius: 0.65rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Research Abstract Topic Classifier")
st.caption(
    "Organize research abstracts with taxonomy-guided AI, grounded summaries, "
    "and dataset-validated literature surveys."
)

if "dataset" not in st.session_state:
    try:
        st.session_state.dataset = load_dataset(SAMPLE_DATASET)
    except DatasetError as exc:
        st.session_state.dataset = pd.DataFrame()
        st.error(f"Could not load the bundled dataset: {exc}")
if "classifications" not in st.session_state:
    st.session_state.classifications = {}
if "summaries" not in st.session_state:
    st.session_state.summaries = {}
if "survey" not in st.session_state:
    st.session_state.survey = None

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Go to", NAVIGATION, label_visibility="collapsed")
    st.divider()
    st.caption(f"Groq model: `{get_model_name()}`")
    st.caption("Configure `GROQ_API_KEY` in `.env` or Streamlit secrets.")

dataset: pd.DataFrame = st.session_state.dataset
classifications: dict[str, list[str]] = st.session_state.classifications


def get_enriched_dataset() -> pd.DataFrame:
    """Join validated AI results to the six core dataset columns."""
    result = dataset.copy()
    result["topic_tags"] = result["paper_id"].map(
        lambda paper_id: "; ".join(classifications.get(paper_id, []))
    )
    result["summary"] = result["paper_id"].map(
        lambda paper_id: st.session_state.summaries.get(paper_id, "")
    )
    return result


def filtered_dataset(frame: pd.DataFrame, include_topics: bool = True) -> pd.DataFrame:
    """Apply the dashboard's title/ID, year, venue, and topic filters."""
    search_col, year_col, venue_col, topic_col = st.columns([2, 1, 1, 1])
    with search_col:
        search = st.text_input("Search title or paper ID", key="dashboard_search")
    with year_col:
        years = sorted(int(year) for year in frame["year"].dropna().unique())
        selected_year = st.selectbox("Publication year", ["All"] + years)
    with venue_col:
        venues = sorted(value for value in frame["venue"].unique() if value)
        selected_venue = st.selectbox("Venue", ["All"] + venues)
    topics = sorted(
        {
            topic
            for tags in classifications.values()
            for topic in tags
        }
    )
    with topic_col:
        topic_options = ["All"] + topics if include_topics else ["All"]
        selected_topic = st.selectbox("Assigned topic", topic_options)

    filtered = frame.copy()
    if search.strip():
        term = search.strip()
        filtered = filtered.loc[
            filtered["title"].str.contains(term, case=False, na=False)
            | filtered["paper_id"].str.contains(term, case=False, na=False)
        ]
    if selected_year != "All":
        filtered = filtered.loc[filtered["year"].eq(selected_year)]
    if selected_venue != "All":
        filtered = filtered.loc[filtered["venue"].eq(selected_venue)]
    if selected_topic != "All":
        filtered = filtered.loc[
            filtered["topic_tags"].apply(
                lambda value: selected_topic in value.split("; ") if value else False
            )
        ]
    return filtered


def render_paper_details(frame: pd.DataFrame) -> None:
    """Show full abstract details for the currently filtered set."""
    if frame.empty:
        st.info("No papers match the selected filters.")
        return
    for row in frame.itertuples(index=False):
        with st.expander(f"{row.paper_id} — {row.title}"):
            st.write(f"**Year:** {row.year if pd.notna(row.year) else 'Not provided'}")
            st.write(f"**Venue:** {row.venue or 'Not provided'}")
            if hasattr(row, "topic_tags") and row.topic_tags:
                st.write(f"**Topics:** {row.topic_tags}")
            if hasattr(row, "summary") and row.summary:
                st.write(f"**Summary:** {row.summary}")
            st.write(f"**Keywords:** {row.keywords or 'Not provided'}")
            st.write(f"**Abstract:** {row.abstract or 'No abstract provided.'}")


if page == "Home Dashboard":
    if dataset.empty:
        st.warning("Upload a valid CSV dataset to begin.")
    else:
        enriched = get_enriched_dataset()
        known_years = dataset["year"].dropna()
        year_range = (
            f"{int(known_years.min())}–{int(known_years.max())}"
            if not known_years.empty
            else "Not available"
        )
        classified_count = dataset["paper_id"].isin(classifications.keys()).sum()
        metrics = st.columns(4)
        metrics[0].metric("Research papers", dataset.shape[0])
        metrics[1].metric("Publication venues", dataset.loc[dataset["venue"].ne(""), "venue"].nunique())
        metrics[2].metric("Publication years", year_range)
        metrics[3].metric("Classified papers", classified_count)

        st.subheader("Find papers")
        filtered = filtered_dataset(enriched)
        st.dataframe(
            filtered[["paper_id", "title", "year", "venue", "topic_tags", "summary"]],
            width="stretch",
            hide_index=True,
        )
        st.subheader("Topic distribution")
        st.plotly_chart(topic_distribution(enriched), width="stretch")
        st.subheader("Recent research papers")
        recent = enriched.sort_values("year", ascending=False, na_position="last").head(5)
        render_paper_details(recent)

elif page == "Upload Dataset":
    st.subheader("Upload research abstracts")
    st.write(
        "Upload a CSV with `paper_id`, `title`, `year`, `venue`, `abstract`, and "
        "`keywords`. Extra columns are accepted but are not used by the app or sent to Groq."
    )
    upload = st.file_uploader("Choose a CSV file", type=["csv"])
    if upload is not None and st.button("Load uploaded dataset", type="primary"):
        try:
            loaded = load_dataset(upload.getvalue())
        except DatasetError as exc:
            st.error(str(exc))
        else:
            st.session_state.dataset = loaded
            st.session_state.classifications = {}
            st.session_state.summaries = {}
            st.session_state.survey = None
            dataset = loaded
            classifications = {}
            st.success(f"Successfully loaded {loaded.shape[0]} research-paper record(s).")
    if not dataset.empty:
        st.metric("Records successfully loaded", dataset.shape[0])
        st.caption("Preview of the six application fields (additional CSV columns are ignored).")
        st.dataframe(dataset.head(10), width="stretch", hide_index=True)
        with st.expander("Show all loaded records"):
            st.dataframe(dataset, width="stretch", hide_index=True)

elif page == "Topic Classification":
    st.subheader("Classify abstracts")
    st.write("Edit the taxonomy below. AI results are restricted to these exact labels.")
    topics_text = st.text_area(
        "One topic per line",
        value="\n".join(DEFAULT_TOPICS),
        height=240,
    )
    if st.button("Classify papers with Groq", type="primary", disabled=dataset.empty):
        progress = None
        try:
            get_api_key()
            topics = [topic.strip() for topic in topics_text.splitlines() if topic.strip()]
            progress = st.progress(0, text="Classifying abstracts…")
            with st.spinner("Classifying papers in small batches…"):
                st.session_state.classifications = classify_papers(
                    dataset,
                    topics,
                    progress_callback=lambda current, total: progress.progress(
                        current / total,
                        text=f"Classified {current} of {total} papers",
                    ),
                )
            progress.empty()
            st.session_state.survey = None
            classified_rows = dataset["paper_id"].isin(
                st.session_state.classifications.keys()
            ).sum()
            st.success(f"Classified {classified_rows} paper(s).")
        except (AIValidationError, GroqConfigurationError, GroqRequestError) as exc:
            if progress is not None:
                progress.empty()
            st.error(str(exc))

    if st.session_state.classifications:
        result = get_enriched_dataset()
        st.dataframe(
            result[["paper_id", "title", "year", "venue", "topic_tags"]],
            width="stretch",
            hide_index=True,
        )
        classified_mask = result["paper_id"].isin(classifications.keys())
        no_tags = (classified_mask & result["topic_tags"].eq("")).sum()
        if no_tags:
            st.info(f"{no_tags} paper(s) had no supported topic in the selected taxonomy.")
    elif dataset.empty:
        st.info("Upload a valid dataset before starting classification.")
    else:
        st.info("Classification results will appear here after processing.")

elif page == "Abstract Summarization":
    st.subheader("Generate approximately 40-word summaries")
    st.write("Summaries use only each paper's title, abstract, keywords, and ID.")
    if st.button("Summarize abstracts with Groq", type="primary", disabled=dataset.empty):
        progress = None
        try:
            get_api_key()
            progress = st.progress(0, text="Preparing abstract summaries…")
            with st.spinner("Summarizing papers in small batches…"):
                st.session_state.summaries = summarize_papers(
                    dataset,
                    progress_callback=lambda current, total: progress.progress(
                        current / total,
                        text=f"Summarized {current} of {total} papers",
                    ),
                )
            progress.empty()
            summarized_rows = dataset["paper_id"].isin(
                st.session_state.summaries.keys()
            ).sum()
            st.success(f"Generated {summarized_rows} summaries.")
        except (AIValidationError, GroqConfigurationError, GroqRequestError) as exc:
            if progress is not None:
                progress.empty()
            st.error(str(exc))
    if st.session_state.summaries:
        summary_frame = dataset.loc[
            dataset["paper_id"].isin(st.session_state.summaries)
        ].copy()
        summary_frame["summary"] = summary_frame["paper_id"].map(st.session_state.summaries)
        st.dataframe(
            summary_frame[["paper_id", "title", "summary"]],
            width="stretch",
            hide_index=True,
        )
    elif dataset.empty:
        st.info("Upload a valid dataset before generating summaries.")
    else:
        st.info("Generated summaries will appear here.")

elif page == "Literature Survey":
    st.subheader("Generate a literature survey")
    topic_list = sorted(
        {topic for tags in classifications.values() for topic in tags}
    )
    if not topic_list:
        st.info("Classify papers first to choose a topic for the literature survey.")
    else:
        selected_topic = st.selectbox("Research topic", topic_list)
        relevant_ids = {
            paper_id
            for paper_id, tags in classifications.items()
            if selected_topic in tags
        }
        relevant_papers = dataset.loc[dataset["paper_id"].isin(relevant_ids)].copy()
        st.caption(f"{relevant_papers.shape[0]} dataset paper(s) match this topic.")
        if st.button("Generate literature survey with Groq", type="primary"):
            try:
                get_api_key()
                with st.spinner("Synthesizing only the selected-topic papers…"):
                    paragraph, cited_ids = generate_literature_survey(
                        selected_topic, relevant_papers
                    )
                st.session_state.survey = {
                    "topic": selected_topic,
                    "paragraph": paragraph,
                    "cited_ids": cited_ids,
                }
            except (AIValidationError, GroqConfigurationError, GroqRequestError) as exc:
                st.session_state.survey = None
                st.error(str(exc))
        survey = st.session_state.survey
        if survey and survey["topic"] == selected_topic:
            st.markdown(survey["paragraph"])
            st.caption("Validated citations: " + ", ".join(survey["cited_ids"]))
            st.download_button(
                "Download survey as TXT",
                data=survey["paragraph"],
                file_name="literature_survey.txt",
                mime="text/plain",
            )

elif page == "Data Visualization":
    st.subheader("Research data visualizations")
    if dataset.empty:
        st.info("Upload a valid dataset to view charts.")
    else:
        enriched = get_enriched_dataset()
        left, right = st.columns(2)
        with left:
            st.plotly_chart(papers_by_year(dataset), width="stretch")
        with right:
            st.plotly_chart(papers_by_venue(dataset), width="stretch")
        st.plotly_chart(topic_distribution(enriched), width="stretch")
        st.plotly_chart(topic_trends(enriched), width="stretch")

elif page == "Download Results":
    st.subheader("Download results")
    if dataset.empty:
        st.info("Upload a valid dataset to enable downloads.")
    else:
        enriched = get_enriched_dataset()
        st.download_button(
            "Download classified dataset as CSV",
            data=enriched.to_csv(index=False).encode("utf-8"),
            file_name="classified_research_papers.csv",
            mime="text/csv",
        )
        summary_frame = dataset.loc[
            dataset["paper_id"].isin(st.session_state.summaries),
            ["paper_id", "title"],
        ].copy()
        summary_frame["summary"] = summary_frame["paper_id"].map(st.session_state.summaries)
        st.download_button(
            "Download summaries as CSV",
            data=summary_frame.to_csv(index=False).encode("utf-8"),
            file_name="research_summaries.csv",
            mime="text/csv",
            disabled=summary_frame.empty,
        )
        survey = st.session_state.survey
        if survey:
            st.download_button(
                "Download literature survey as TXT",
                data=survey["paragraph"],
                file_name="literature_survey.txt",
                mime="text/plain",
            )

st.divider()
st.caption(
    "AI outputs are checked before display. Review generated summaries and classifications "
    "before using them in academic work."
)
