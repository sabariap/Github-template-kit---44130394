"""Opt-in live Groq tests; these make real API calls and may incur usage."""

from __future__ import annotations

import os
import secrets
import unittest
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from modules.classifier import DEFAULT_TOPICS, classify_papers
from modules.data_loader import load_dataset
from modules.groq_client import GroqRequestError, generate_json
from modules.literature_survey import generate_literature_survey
from modules.summarizer import summarize_papers

load_dotenv()
LIVE_GROQ_TESTS_ENABLED = (
    os.getenv("RUN_GROQ_INTEGRATION_TESTS") == "1"
    and bool(os.getenv("GROQ_API_KEY", "").strip())
)


@unittest.skipUnless(
    LIVE_GROQ_TESTS_ENABLED,
    "Set RUN_GROQ_INTEGRATION_TESTS=1 and GROQ_API_KEY to run live Groq tests.",
)
class Groq02FeatureIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        project_root = Path(__file__).resolve().parents[1]
        cls.paper = load_dataset(project_root / "data" / "paper_abstracts.csv").iloc[[0]]

    def test_live_topic_classification(self):
        result = classify_papers(self.paper, DEFAULT_TOPICS)
        self.assertEqual(set(result), set(self.paper["paper_id"]))

    def test_live_abstract_summary_generation(self):
        result = summarize_papers(self.paper)
        self.assertEqual(set(result), set(self.paper["paper_id"]))
        self.assertGreaterEqual(len(result[self.paper.iloc[0]["paper_id"]].split()), 30)

    def test_live_literature_survey_generation(self):
        paragraph, cited_ids = generate_literature_survey("Machine Learning", self.paper)
        self.assertTrue(paragraph)
        self.assertTrue(set(cited_ids).issubset(set(self.paper["paper_id"])))


@unittest.skipUnless(
    os.getenv("RUN_GROQ_INVALID_KEY_TEST") == "1",
    "Set RUN_GROQ_INVALID_KEY_TEST=1 to send a request with an ephemeral invalid key.",
)
class Groq03AuthenticationIntegrationTests(unittest.TestCase):
    def test_invalid_key_is_reported_without_exposing_it(self):
        ephemeral_invalid_key = secrets.token_urlsafe(32)
        client = Groq(
            api_key=ephemeral_invalid_key,
            max_retries=0,
            timeout=20.0,
        )
        with self.assertRaisesRegex(GroqRequestError, "rejected the API key"):
            generate_json("Return a JSON object.", "{}", client=client)


@unittest.skipUnless(
    LIVE_GROQ_TESTS_ENABLED,
    "Set RUN_GROQ_INTEGRATION_TESTS=1 and GROQ_API_KEY to run live Groq tests.",
)
class Groq01BasicChatIntegrationTests(unittest.TestCase):
    def test_basic_chat_completion_before_feature_requests(self):
        result = generate_json(
            "Return a JSON object with an 'ok' boolean set to true.",
            "Confirm the Groq chat completion is available.",
        )
        self.assertEqual(result, {"ok": True})


if __name__ == "__main__":
    unittest.main()
