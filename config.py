"""Shared model and environment configuration for ADK agents."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.models.lite_llm import LiteLlm

# Load variables from a local .env file when present (project dir, then parent).
_PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(_PROJECT_DIR / ".env")
load_dotenv(_PROJECT_DIR.parent / ".env", override=False)

MODEL_NAME = "openai/jwwqblcgkizlhxjjbkcp"
API_BASE = "https://api.lehmus-ai.oulu.fi/v1"
API_KEY_ENV = "LEHMUS_API_KEY"


def get_api_key() -> str:
    """Return the Lehmus API key from the environment."""
    api_key = os.getenv(API_KEY_ENV)
    if not api_key:
        raise EnvironmentError(
            f"Missing {API_KEY_ENV}. Copy .env.example to .env and set your key."
        )
    return api_key


def create_model() -> LiteLlm:
    """Create a reusable LiteLlm model for OpenAI-compatible Lehmus endpoints.

    ADK 2.14.1's LiteLlm accepts a model string plus kwargs forwarded to
    litellm completion calls (for example api_base and api_key).
    """
    return LiteLlm(
        model=MODEL_NAME,
        api_base=API_BASE,
        api_key=get_api_key(),
    )
