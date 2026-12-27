"""Settings lookup. Order: environment variable (local .env or shell), then Streamlit secrets (Streamlit Cloud).

Values are never printed or logged. Placeholder values from .env.example are treated as missing."""
from __future__ import annotations

import os
from typing import Any, Mapping

PLACEHOLDERS = {"", "your-key-here", "changeme", "replace-me", "xxx"}


def get_setting(name: str, secrets: Mapping[str, Any] | None = None) -> str | None:
    value = os.getenv(name)
    if not value and secrets is not None:
        try:
            value = secrets.get(name)
        except Exception:  # no secrets.toml locally: Streamlit raises, which simply means "not set"
            value = None
    value = str(value).strip() if value is not None else ""
    return None if value.lower() in PLACEHOLDERS else value


def api_key_source(secrets: Mapping[str, Any] | None = None) -> str:
    """Where the AI key came from: 'environment', 'secrets' or 'missing'. Never returns the key itself."""
    if get_setting("ANTHROPIC_API_KEY") is not None:
        return "environment"
    if get_setting("ANTHROPIC_API_KEY", secrets) is not None:
        return "secrets"
    return "missing"
