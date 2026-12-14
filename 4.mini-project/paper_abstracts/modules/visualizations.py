"""Pandas aggregations and Plotly chart builders."""

from __future__ import annotations

import pandas as pd
import plotly.express as px


def papers_by_year(frame: pd.DataFrame):
    counts = (
        frame.dropna(subset=["year"])
        .groupby("year", as_index=False)
        .size()
        .rename(columns={"size": "papers"})
    )
    return px.bar(counts, x="year", y="papers", title="Research papers by year")


def papers_by_venue(frame: pd.DataFrame):
    counts = (
        frame.loc[frame["venue"].ne("")]
        .groupby("venue", as_index=False)
        .size()
        .rename(columns={"size": "papers"})
        .sort_values("papers", ascending=False)
    )
    return px.bar(counts, x="venue", y="papers", title="Research papers by venue")


def topic_distribution(frame: pd.DataFrame):
    counts = _topic_counts(frame)
    return px.bar(counts, x="topic", y="papers", title="Topic distribution")


def topic_trends(frame: pd.DataFrame):
    expanded = _explode_topics(frame)
    counts = (
        expanded.dropna(subset=["year"])
        .groupby(["year", "topic"], as_index=False)
        .size()
        .rename(columns={"size": "papers"})
    )
    return px.line(
        counts, x="year", y="papers", color="topic", markers=True,
        title="Topic trends by publication year",
    )


def _explode_topics(frame: pd.DataFrame) -> pd.DataFrame:
    if "topic_tags" not in frame.columns or frame.empty:
        return pd.DataFrame(columns=["year", "topic"])
    topic_values = [
        value.split("; ") if isinstance(value, str) and value else []
        for value in frame["topic_tags"].tolist()
    ]
    expanded = pd.DataFrame({"year": frame["year"].tolist()}, index=frame.index)
    expanded["topic"] = pd.Series(topic_values, index=frame.index, dtype=object)
    return expanded.explode("topic").dropna(subset=["topic"]).loc[
        lambda data: data["topic"].ne("")
    ]


def _topic_counts(frame: pd.DataFrame) -> pd.DataFrame:
    expanded = _explode_topics(frame)
    return (
        expanded.groupby("topic", as_index=False)
        .size()
        .rename(columns={"size": "papers"})
        .sort_values("papers", ascending=False)
    )
