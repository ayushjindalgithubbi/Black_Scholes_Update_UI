import pathlib

from modules import ai_agent
from modules.config import api_key_source, get_setting


def test_missing_key_returns_none(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert get_setting("ANTHROPIC_API_KEY") is None
    assert api_key_source() == "missing"


def test_placeholder_key_is_treated_as_missing(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "your-key-here")
    assert get_setting("ANTHROPIC_API_KEY") is None


def test_environment_key_is_used_and_reported_without_revealing_it(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-value")
    assert get_setting("ANTHROPIC_API_KEY") == "test-key-value"
    assert api_key_source() == "environment"
    assert "test-key-value" not in api_key_source()


class FakeSecrets(dict):
    pass


def test_streamlit_secrets_are_used_when_env_missing(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert get_setting("ANTHROPIC_API_KEY", FakeSecrets(ANTHROPIC_API_KEY="from-secrets")) == "from-secrets"
    assert api_key_source(FakeSecrets(ANTHROPIC_API_KEY="from-secrets")) == "secrets"


def test_secrets_lookup_that_raises_is_treated_as_missing(monkeypatch):
    class Broken:
        def get(self, *a, **k):
            raise RuntimeError("no secrets.toml")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert get_setting("ANTHROPIC_API_KEY", Broken()) is None


def test_no_key_means_template_answers_without_network(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from modules.black_scholes import bs_price  # noqa: F401  (ensures engine import path is valid)
    res = ai_agent.engine_results(100, 100, 1, 0.05, 0.2, 0, "call")
    text, mode = ai_agent.answer("What is the premium?", res)
    assert mode == "template"
    assert "10.45" in text


def test_env_example_contains_no_real_key():
    text = pathlib.Path(__file__).resolve().parents[1].joinpath(".env.example").read_text()
    for line in text.splitlines():
        if line.startswith("ANTHROPIC_API_KEY="):
            assert line.split("=", 1)[1].strip() == ""
