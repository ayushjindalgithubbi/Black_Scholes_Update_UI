"""Dashboard rendering through Streamlit's headless AppTest runner. No network: Yahoo is faked as offline."""
import pytest
import streamlit as st
import yfinance as yf
from streamlit.testing.v1 import AppTest

import pathlib

APP = str(pathlib.Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["Market Overview", "Black–Scholes Pricing", "Payoff Simulator", "Greeks & Volatility Lab", "3D Analytics & AI Research"]
ONLINE = "Online · Yahoo Finance"
DEMO = "Offline demo · simulated data"


@pytest.fixture(autouse=True)
def clean_state():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def radio(at, label):
    for r in at.sidebar.radio:
        if r.label == label:
            return r
    raise AssertionError(f"radio {label!r} not found")


def all_text(at):
    return " ".join([m.value for m in at.markdown] + [w.value for w in at.warning] + [i.value for i in at.info])


def boot(no_network=None):
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_demo_mode_renders_every_page_and_labels_simulated(page):
    at = boot()
    radio(at, "Data mode").set_value(DEMO).run()
    radio(at, "Navigate").set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "SIMULATED" in all_text(at)


@pytest.mark.parametrize("page", PAGES)
def test_online_failure_does_not_crash_any_page(page, no_network):
    at = boot()
    radio(at, "Navigate").set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("unavailable" in w.value for w in at.warning)


def test_online_failure_never_shows_simulated_label(no_network):
    at = boot()
    radio(at, "Navigate").set_value("Market Overview").run()
    assert "SIMULATED DEMO DATA" not in all_text(at)


def test_online_failure_keeps_manual_pricing_inputs(no_network):
    at = boot()
    radio(at, "Navigate").set_value("Black–Scholes Pricing").run()
    assert not at.exception
    assert len(at.number_input) >= 3  # spot, strike, manual volatility


def test_invalid_custom_ticker_is_reported_without_crash(no_network):
    """The fixed list and its "Custom ticker…" entry are gone, so the symbol is now typed into the instrument finder."""
    at = boot()
    at.button(key="open_finder").click().run()
    at.text_input(key="search_query").set_value("BAD TICKER").run()
    assert not at.exception
    assert any("Search is unavailable" in w.value for w in at.warning)
    assert not any(b.key == "search_exact" for b in at.button)  # not a possible symbol, so it cannot be loaded as one


def test_demo_mode_makes_no_yahoo_calls(monkeypatch):
    import yfinance as yf
    calls = []

    class Spy:
        def __init__(self, *a, **k):
            calls.append(a)
            raise AssertionError("Yahoo must not be called in demo mode")

    monkeypatch.setattr(yf, "Ticker", Spy)
    at = boot()           # first run starts in Online mode, so clear the record before switching to demo
    calls.clear()
    radio(at, "Data mode").set_value(DEMO).run()
    radio(at, "Navigate").set_value("Black–Scholes Pricing").run()
    assert not at.exception
    assert calls == []


def test_missing_api_key_uses_template_assistant(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    at = boot()
    radio(at, "Data mode").set_value(DEMO).run()
    radio(at, "Navigate").set_value("3D Analytics & AI Research").run()
    at.chat_input[0].set_value("Explain the delta").run()
    assert not at.exception
    assert "template mode" in all_text(at) or "Engine summary" in all_text(at)
