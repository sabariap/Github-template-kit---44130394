"""Groq client configuration and real connection-error handling tests."""

from __future__ import annotations

import os
import secrets
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from groq import APIStatusError, Groq

from modules.groq_client import (
    DEFAULT_MODEL_NAME,
    GROQ_BASE_URL,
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

    def test_default_model_is_the_supported_groq_model(self):
        with patch.dict(os.environ, {"GROQ_MODEL": ""}):
            with patch("modules.groq_client._read_secret", return_value=""):
                self.assertEqual(get_model_name(), "openai/gpt-oss-120b")
        self.assertEqual(DEFAULT_MODEL_NAME, "openai/gpt-oss-120b")

    def test_client_is_reused_for_same_configuration(self):
        generated_key = secrets.token_urlsafe(32)
        _cached_client.clear()
        try:
            with (
                patch("modules.groq_client.get_api_key", return_value=generated_key),
                patch("modules.groq_client.get_model_name", return_value="test-model"),
                patch("modules.groq_client.Groq") as groq_constructor,
            ):
                first = get_groq_client()
                second = get_groq_client()
            self.assertIs(first, second)
            groq_constructor.assert_called_once_with(
                api_key=generated_key,
                base_url=GROQ_BASE_URL,
                max_retries=0,
                timeout=60.0,
            )
        finally:
            _cached_client.clear()

    def test_chat_completion_uses_configured_model_and_supported_parameters(self):
        client = Mock()
        client.chat.completions.create.return_value.choices = [
            Mock(message=Mock(content='{"ok": true}'))
        ]
        with patch(
            "modules.groq_client.get_model_name",
            return_value=DEFAULT_MODEL_NAME,
        ):
            result = generate_json("Return JSON.", "{}", client=client)

        self.assertEqual(result, {"ok": True})
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "openai/gpt-oss-120b")
        self.assertEqual(request["temperature"], 0.1)
        self.assertEqual(request["max_completion_tokens"], 3000)
        self.assertNotIn("max_tokens", request)
        self.assertEqual(request["response_format"], {"type": "json_object"})

    def test_api_error_detail_is_shown_without_credentials(self):
        api_key = "gsk_test-secret"
        error = APIStatusError(
            "Groq API error",
            response=httpx.Response(
                404,
                request=httpx.Request("POST", GROQ_BASE_URL),
            ),
            body={
                "error": {
                    "message": f"Invalid model; token {api_key} Bearer abc123",
                }
            },
        )
        client = Mock(api_key=api_key)
        client.chat.completions.create.side_effect = error
        with patch(
            "modules.groq_client.get_model_name",
            return_value=DEFAULT_MODEL_NAME,
        ):
            with self.assertRaises(GroqRequestError) as raised:
                generate_json("Return JSON.", "{}", client=client)

        message = str(raised.exception)
        self.assertIn("Invalid model", message)
        self.assertIn("HTTP status 404", message)
        self.assertNotIn(api_key, message)
        self.assertNotIn("abc123", message)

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
