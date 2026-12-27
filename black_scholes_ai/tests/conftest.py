import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    """Retry logic is exercised in tests without real sleeping."""
    from modules import market_data
    monkeypatch.setattr(market_data, "RETRY_DELAYS", (0.0, 0.0))


@pytest.fixture(autouse=True)
def no_search_cooldown():
    """The pause after a Yahoo rate limit is shared by the whole process, so no test may inherit it."""
    from modules.instrument_search import COOLDOWN
    COOLDOWN.reset()
    yield
    COOLDOWN.reset()


@pytest.fixture
def no_network(monkeypatch):
    """Replace every yfinance entry point the app uses with one that fails the way an offline sandbox does."""
    import yfinance as yf

    class Offline:
        def __init__(self, *a, **k):
            raise ConnectionError("Failed to perform, curl: (6) Could not resolve host (simulated offline)")

    for name in ("Ticker", "Search", "Lookup"):
        monkeypatch.setattr(yf, name, Offline)
    return Offline


@pytest.fixture
def yahoo(monkeypatch):
    """An in-memory Yahoo Finance with a handful of instruments. See tests/fake_yahoo.py."""
    from tests.fake_yahoo import FakeYahoo
    fake = FakeYahoo()
    fake.install(monkeypatch)
    return fake
