"""OpenAI-compatible provider configuration helpers."""
from __future__ import annotations

import os
from dataclasses import dataclass


DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    model: str
    api_key: str
    base_url: str


def resolve_provider_config(
    *,
    model: str,
    api_key_env: str = "OPENAI_API_KEY",
    base_url_env: str = "OPENAI_BASE_URL",
    api_key: str | None = None,
    base_url: str | None = None,
) -> OpenAICompatibleConfig:
    key = api_key or os.getenv(api_key_env) or (os.getenv("OPENAI_API_KEY") if api_key_env == "OPENAI_API_KEY" else None) or ""
    url = (
        base_url
        or os.getenv(base_url_env)
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("OPENAI_API_BASE")
        or DEFAULT_OPENAI_BASE_URL
    )
    return OpenAICompatibleConfig(model=model, api_key=key, base_url=url.rstrip("/"))
