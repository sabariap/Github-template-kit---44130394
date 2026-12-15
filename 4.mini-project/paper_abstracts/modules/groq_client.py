"""Small, centralized Groq client with safe configuration and JSON responses."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    Groq,
    RateLimitError,
)
from streamlit.errors import StreamlitSecretNotFoundError

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL_NAME = "openai/gpt-oss-120b"
MODEL_NAME = DEFAULT_MODEL_NAME
MAX_RETRIES = 2
REQUEST_TIMEOUT_SECONDS = 60.0


class GroqConfigurationError(RuntimeError):
    """Raised when the Groq API key is not configured."""


class GroqRequestError(RuntimeError):
    """Raised when a Groq request fails or returns unusable content."""


def _read_secret(name: str) -> str:
    try:
        return str(st.secrets[name]).strip()
    except (KeyError, StreamlitSecretNotFoundError):
        return ""


def get_api_key() -> str:
    """Read the key from the process environment, .env, or Streamlit secrets."""
    load_dotenv()
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key

    secret_key = _read_secret("GROQ_API_KEY")
    if not secret_key:
        raise GroqConfigurationError(
            "Groq API key not found. Add GROQ_API_KEY to your .env file or Streamlit secrets."
        )
    return secret_key


def get_model_name() -> str:
    """Resolve the configured model, with a supported production default."""
    load_dotenv()
    return (
        os.getenv("GROQ_MODEL", "").strip()
        or _read_secret("GROQ_MODEL")
        or DEFAULT_MODEL_NAME
    )


@st.cache_resource(show_spinner=False)
def _cached_client(api_key: str, model_name: str) -> Groq:
    """Reuse one SDK client per configured key/model within the Streamlit process."""
    return Groq(
        api_key=api_key,
        base_url=GROQ_BASE_URL,
        max_retries=0,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )


def get_groq_client() -> Groq:
    """Get the reusable Groq SDK client without exposing its credentials."""
    return _cached_client(get_api_key(), get_model_name())


def _api_error_message(exc: APIStatusError, client: Groq) -> str:
    """Return Groq's error detail with credential-like values redacted."""
    body = exc.body
    message = None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = error.get("message")
        elif isinstance(error, str):
            message = error
        if not isinstance(message, str):
            message = body.get("message")
    if not isinstance(message, str) or not message.strip():
        message = str(exc)

    api_key = getattr(client, "api_key", "")
    if isinstance(api_key, str) and api_key:
        message = message.replace(api_key, "[REDACTED]")
    message = re.sub(r"(?i)\bBearer\s+\S+", "Bearer [REDACTED]", message)
    message = re.sub(r"\bgsk_[A-Za-z0-9_-]+", "[REDACTED]", message)
    return message.strip()


def generate_json(
    system_prompt: str,
    user_prompt: str,
    *,
    client: Groq | None = None,
) -> dict[str, Any]:
    """Send a JSON-mode chat request, retrying transient failures with a small cap."""
    groq_client = client or get_groq_client()
    model_name = get_model_name()

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = groq_client.chat.completions.create(
                model=model_name,
                temperature=0.1,
                max_completion_tokens=3000,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        except AuthenticationError as exc:
            raise GroqRequestError(
                f"Groq rejected the API key (HTTP status {exc.status_code}): "
                f"{_api_error_message(exc, groq_client)}"
            ) from exc
        except RateLimitError as exc:
            if attempt < MAX_RETRIES:
                time.sleep(0.5 * (2**attempt))
                continue
            raise GroqRequestError(
                f"Groq rate limit reached after retries (HTTP status {exc.status_code}): "
                f"{_api_error_message(exc, groq_client)}"
            ) from exc
        except APIConnectionError as exc:
            if attempt < MAX_RETRIES:
                time.sleep(0.5 * (2**attempt))
                continue
            raise GroqRequestError(
                "Could not connect to Groq after retries. Check your connection and try again."
            ) from exc
        except APIStatusError as exc:
            if exc.status_code >= 500 and attempt < MAX_RETRIES:
                time.sleep(0.5 * (2**attempt))
                continue
            raise GroqRequestError(
                f"Groq request failed with HTTP status {exc.status_code}: "
                f"{_api_error_message(exc, groq_client)}"
            ) from exc

        if not response.choices:
            raise GroqRequestError("Groq returned no completion choices.")
        content = response.choices[0].message.content
        if not content:
            raise GroqRequestError("Groq returned an empty response.")
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            if attempt < MAX_RETRIES:
                time.sleep(0.5 * (2**attempt))
                continue
            raise GroqRequestError("Groq returned invalid JSON after retries.") from exc
        if not isinstance(parsed, dict):
            raise GroqRequestError("Groq returned JSON in an unexpected format.")
        return parsed

    raise GroqRequestError("Groq could not return a valid response after retries.")
