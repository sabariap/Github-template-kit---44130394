"""Focused tests for data handling and AI-output validation (no API calls)."""

from __future__ import annotations

import unittest

import pandas as pd

from modules.classifier import (
    AIValidationError,
    validate_abstract_lengths,
    validate_classification_response,
)
from modules.data_loader import DatasetError, load_dataset, papers_with_abstracts
from modules.literature_survey import validate_survey
from modules.summarizer import validate_summaries
from modules.visualizations import topic_distribution, topic_trends


def csv_bytes(rows: str) -> bytes:
    header = "paper_id,title,year,venue,abstract,keywords,extra\n"
    return (header + rows).encode("utf-8")


class DatasetTests(unittest.TestCase):
    def test_valid_csv_accepts_extra_columns_and_keeps_only_core_fields(self):
        frame = load_dataset(csv_bytes("P1,Title,2024,Venue,Abstract,AI,unused\n"))
        self.assertEqual(list(frame.columns), [
            "paper_id", "title", "year", "venue", "abstract", "keywords"
        ])
        self.assertEqual(len(frame), 1)

    def test_empty_csv_is_rejected(self):
        with self.assertRaisesRegex(DatasetError, "empty"):
            load_dataset(b"")

    def test_header_only_csv_is_rejected(self):
        with self.assertRaisesRegex(DatasetError, "no research-paper records"):
            load_dataset(
                b"paper_id,title,year,venue,abstract,keywords\n"
            )

    def test_missing_mandatory_columns_are_reported(self):
        with self.assertRaisesRegex(DatasetError, "keywords"):
            load_dataset(b"paper_id,title\nP1,Title\n")

    def test_empty_abstract_is_retained_but_excluded_from_ai_processing(self):
        frame = load_dataset(csv_bytes("P1,Title,2024,Venue,,AI,\n"))
        self.assertEqual(frame.loc[0, "abstract"], "")
        self.assertTrue(papers_with_abstracts(frame).empty)

    def test_long_abstract_is_not_truncated_during_loading(self):
        abstract = "A" * 30000
        frame = load_dataset(csv_bytes(f"P1,Title,2024,Venue,{abstract},AI,\n"))
        eligible = papers_with_abstracts(frame)
        self.assertEqual(len(eligible.loc[0, "abstract"]), 30000)

    def test_long_abstract_is_flagged_before_ai_processing(self):
        frame = pd.DataFrame(
            {"paper_id": ["P1"], "abstract": ["A" * 30000]}
        )
        with self.assertRaisesRegex(AIValidationError, "20,000-character"):
            validate_abstract_lengths(frame)


class AIOutputValidationTests(unittest.TestCase):
    def test_normal_classification_accepts_exact_taxonomy_tag(self):
        result = validate_classification_response(
            {"papers": [{"paper_id": "P1", "topic_tags": ["Machine Learning"]}]},
            {"P1"},
            ["Machine Learning"],
        )
        self.assertEqual(result["P1"], ["Machine Learning"])

    def test_out_of_taxonomy_classification_is_rejected(self):
        with self.assertRaisesRegex(AIValidationError, "outside"):
            validate_classification_response(
                {"papers": [{"paper_id": "P1", "topic_tags": ["Astrophysics"]}]},
                {"P1"},
                ["Machine Learning"],
            )

    def test_classification_without_a_supported_tag_is_rejected(self):
        with self.assertRaisesRegex(AIValidationError, "between one and three"):
            validate_classification_response(
                {"papers": [{"paper_id": "P1", "topic_tags": []}]},
                {"P1"},
                ["Machine Learning"],
            )

    def test_summary_validation_accepts_approximately_40_words(self):
        summary = " ".join(["evidence"] * 40)
        result = validate_summaries(
            {"summaries": [{"paper_id": "P1", "summary": summary}]}, {"P1"}
        )
        self.assertEqual(result["P1"], summary)

    def test_summary_validation_rejects_missing_or_too_short_summary(self):
        with self.assertRaisesRegex(AIValidationError, "approximately 40"):
            validate_summaries(
                {"summaries": [{"paper_id": "P1", "summary": "Only a few words."}]},
                {"P1"},
            )

    def test_literature_survey_accepts_dataset_citation(self):
        paragraph, ids = validate_survey(
            {
                "paragraph": "Studies report improvements in screening [P1].",
                "cited_paper_ids": ["P1"],
            },
            {"P1"},
            {"P1"},
        )
        self.assertEqual(ids, ["P1"])
        self.assertIn("[P1]", paragraph)

    def test_invalid_paper_id_citation_is_rejected(self):
        with self.assertRaisesRegex(AIValidationError, "unknown paper"):
            validate_survey(
                {
                    "paragraph": "Prior work reports progress [UNKNOWN].",
                    "cited_paper_ids": ["UNKNOWN"],
                },
                {"P1"},
                {"P1"},
            )


class VisualizationTests(unittest.TestCase):
    def test_topic_distribution_counts_each_assigned_tag(self):
        frame = pd.DataFrame(
            {
                "year": pd.Series([2024, 2024, 2025], dtype="Int64"),
                "topic_tags": ["AI; ML", "AI", "ML"],
            }
        )
        chart = topic_distribution(frame)
        counts = dict(zip(chart.data[0].x, chart.data[0].y))
        self.assertEqual(counts, {"AI": 2, "ML": 2})

    def test_topic_trends_group_by_year_and_topic(self):
        frame = pd.DataFrame(
            {
                "year": pd.Series([2024, 2024, 2025], dtype="Int64"),
                "topic_tags": ["AI; ML", "AI", "ML"],
            }
        )
        chart = topic_trends(frame)
        trends = {
            trace.name: dict(zip(trace.x, trace.y))
            for trace in chart.data
        }
        self.assertEqual(trends["AI"], {2024: 2})
        self.assertEqual(trends["ML"], {2024: 1, 2025: 1})


if __name__ == "__main__":
    unittest.main()
