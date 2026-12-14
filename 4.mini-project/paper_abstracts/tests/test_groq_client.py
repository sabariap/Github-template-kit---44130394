"""Groq client configuration and real connection-error handling tests."""

from __future__ import annotations

import os
import secrets
import unittest
from pathlib import Path
from unittest.mock import patch

from groq import Groq

from modules.groq_client import (
    GroqConfigurationError,
    GroqRequestError,
    _cached_client,
    generate_json,
    get_api_key,
    get_groq_client,
    get_model_name,
)


class GroqConfigurationTests(unittest.TestCase):
    def test_api_key_is_read_from_environment(self):
        generated_key = secrets.token_urlsafe(32)
        with patch.dict(os.environ, {"GROQ_API_KEY": generated_key}):
            self.assertEqual(get_api_key(), generated_key)

    def test_missing_api_key_has_a_safe_configuration_error(self):
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": ""}),
            patch("modules.groq_client._read_secret", return_value=""),
        ):
            with self.assertRaisesRegex(GroqConfigurationError, "API key not found"):
                get_api_key()

    def test_model_can_be_configured_through_environment(self):
        with patch.dict(os.environ, {"GROQ_MODEL": "configured-model"}):
            self.assertEqual(get_model_name(), "configured-model")

    def test_client_is_reused_for_same_configuration(self):
        generated_key = secrets.token_urlsafe(32)
        _cached_client.clear()
        try:
            with (
                patch("modules.groq_client.get_api_key", return_value=generated_key),
                patch("modules.groq_client.get_model_name", return_value="test-model"),
            ):
                first = get_groq_client()
                second = get_groq_client()
            self.assertIs(first, second)
        finally:
            _cached_client.clear()

    def test_env_file_is_git_ignored(self):
        project_root = Path(__file__).resolve().parents[1]
        ignored_entries = (project_root / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn(".env", ignored_entries)

    def test_local_connection_failure_returns_clear_error(self):
        client = Groq(
            api_key=secrets.token_urlsafe(32),
            base_url="http://127.0.0.1:1",
            max_retries=0,
            timeout=1.0,
        )
        with self.assertRaisesRegex(GroqRequestError, "Could not connect to Groq"):
            generate_json("Return JSON.", "{}", client=client)


if __name__ == "__main__":
    unittest.main()
