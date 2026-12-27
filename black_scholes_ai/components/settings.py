"""Streamlit-aware settings access (adds st.secrets to the plain config lookup)."""
import streamlit as st

from modules.config import get_setting


def _secrets():
    try:
        return st.secrets
    except Exception:
        return None


def anthropic_api_key() -> str | None:
    return get_setting("ANTHROPIC_API_KEY", _secrets())


def anthropic_model() -> str | None:
    return get_setting("ANTHROPIC_MODEL", _secrets())


def chart_renderer() -> str:
    """'smooth' (default) or 'native', which uses Streamlit's own Plotly element."""
    return "native" if (get_setting("CHART_RENDERER", _secrets()) or "").lower() == "native" else "smooth"
