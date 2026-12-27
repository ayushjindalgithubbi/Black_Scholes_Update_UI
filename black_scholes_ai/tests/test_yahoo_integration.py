"""Yahoo Finance integration: every failure mode must surface as a classified MarketDataError, never a crash
and never a fabricated price. A fake yfinance.Ticker is used so these tests run offline and deterministically."""
from datetime import date

import numpy as np
import pandas as pd
import pytest
import requests
import yfinance as yf

from modules import market_data as md
from modules.option_chain import get_chain, market_premium


def fake_ticker(monkeypatch, *, history=None, history_exc=None, options=None, chain=None, chain_exc=None, log=None):
    class _Ticker:
        def __init__(self, symbol):
            self.symbol = symbol

        def history(self, **kwargs):
            if log is not None:
                log.append(kwargs)
            if history_exc is not None:
                raise history_exc
            return history if history is not None else pd.DataFrame()

        @property
        def options(self):
            if history_exc is not None:
                raise history_exc
            return options or []

        def option_chain(self, expiry):
            if chain_exc is not None:
                raise chain_exc
            return chain

        @property
        def info(self):
            return {}

    monkeypatch.setattr(yf, "Ticker", _Ticker)


def good_history(n=5):
    idx = pd.bdate_range("2026-12-01", periods=n)
    return pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0,
                         "Close": np.linspace(100, 104, n), "Volume": 1000}, index=idx)


# --- Connection failures ---------------------------------------------------------------

def test_connection_failure_is_classified_and_retried(monkeypatch):
    calls = []
    fake_ticker(monkeypatch, history_exc=ConnectionError("Could not resolve host"), log=calls)
    with pytest.raises(md.MarketDataError) as info:
        md.fetch_history("TCS.NS", date(2026, 1, 1), date(2026, 6, 1))
    assert info.value.kind == "network"
    assert len(calls) == md.MAX_ATTEMPTS  # bounded retries, not an infinite loop


def test_timeout_is_classified(monkeypatch):
    fake_ticker(monkeypatch, history_exc=TimeoutError("read timed out"))
    with pytest.raises(md.MarketDataError) as info:
        md.fetch_history("INFY.NS", date(2026, 1, 1), date(2026, 6, 1))
    assert info.value.kind == "timeout"


def test_requests_timeout_is_classified(monkeypatch):
    fake_ticker(monkeypatch, history_exc=requests.Timeout("request timed out"))
    with pytest.raises(md.MarketDataError) as info:
        md.fetch_history("INFY.NS", date(2026, 1, 1), date(2026, 6, 1))
    assert info.value.kind == "timeout"


def test_rate_limit_is_classified(monkeypatch):
    fake_ticker(monkeypatch, history_exc=Exception("429 Client Error: Too Many Requests"))
    with pytest.raises(md.MarketDataError) as info:
        md.fetch_history("AAPL", date(2026, 1, 1), date(2026, 6, 1))
    assert info.value.kind == "rate_limited"


def test_unknown_error_is_not_retried(monkeypatch):
    calls = []
    fake_ticker(monkeypatch, history_exc=ValueError("bad payload"), log=calls)
    with pytest.raises(md.MarketDataError) as info:
        md.fetch_history("AAPL", date(2026, 1, 1), date(2026, 6, 1))
    assert info.value.kind == "unknown"
    assert len(calls) == 1


def test_transient_failure_then_success_returns_data(monkeypatch):
    attempts = {"n": 0}
    df = good_history()

    class Flaky:
        def __init__(self, *a, **k):
            pass

        def history(self, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise ConnectionError("Could not resolve host")
            return df

    monkeypatch.setattr(yf, "Ticker", Flaky)
    out = md.fetch_history("TCS.NS", date(2026, 12, 1), date(2026, 12, 10))
    assert attempts["n"] == 2
    assert not out.empty


def test_real_offline_environment_fails_cleanly(no_network):
    """Sandbox-style DNS failure is reported as a network error. It is not treated as a code defect."""
    with pytest.raises(md.MarketDataError) as info:
        md.fetch_history("TCS.NS", date(2026, 1, 1), date(2026, 6, 1))
    assert info.value.kind == "network"


# --- Timeouts are passed to the provider ----------------------------------------------

def test_history_request_sends_timeout_and_unadjusted_prices(monkeypatch):
    log = []
    fake_ticker(monkeypatch, history=good_history(), log=log)
    md.fetch_history("TCS.NS", date(2026, 12, 1), date(2026, 12, 10))
    assert log[0]["timeout"] == md.REQUEST_TIMEOUT
    assert log[0]["auto_adjust"] is False


def test_yfinance_exceptions_are_not_hidden_so_failures_can_be_classified():
    assert yf.config.debug.hide_exceptions is False


def test_delisted_symbol_is_invalid_ticker_and_not_retried(monkeypatch):
    calls = []
    fake_ticker(monkeypatch, history_exc=Exception("XYZ.NS: possibly delisted; no timezone found"), log=calls)
    with pytest.raises(md.MarketDataError) as info:
        md.fetch_history("XYZ.NS", date(2026, 1, 1), date(2026, 6, 1))
    assert info.value.kind == "invalid_ticker"
    assert len(calls) == 1


# --- Invalid tickers and bad ranges -----------------------------------------------------

@pytest.mark.parametrize("bad", ["", "   ", "TCS INFY", "A/B", "X" * 30])
def test_invalid_ticker_symbols(bad):
    with pytest.raises(md.MarketDataError) as info:
        md.normalise_ticker(bad)
    assert info.value.kind == "invalid_ticker"


def test_valid_symbols_are_normalised():
    assert md.normalise_ticker(" reliance.ns ") == "RELIANCE.NS"
    assert md.normalise_ticker("^NSEI") == "^NSEI"


def test_end_before_start_is_rejected(monkeypatch):
    fake_ticker(monkeypatch, history=good_history())
    with pytest.raises(md.MarketDataError) as info:
        md.fetch_history("TCS.NS", date(2026, 6, 1), date(2026, 1, 1))
    assert info.value.kind == "invalid_range"


# --- Empty historical data -----------------------------------------------------------------

def test_empty_history_raises_empty_kind(monkeypatch):
    fake_ticker(monkeypatch, history=pd.DataFrame())
    with pytest.raises(md.MarketDataError, match="No price history") as info:
        md.fetch_history("NOSUCH.NS", date(2026, 1, 1), date(2026, 2, 1))
    assert info.value.kind == "empty"


def test_history_with_only_nan_closes_is_empty(monkeypatch):
    df = good_history()
    df["Close"] = np.nan
    fake_ticker(monkeypatch, history=df)
    with pytest.raises(md.MarketDataError) as info:
        md.fetch_history("TCS.NS", date(2026, 12, 1), date(2026, 12, 10))
    assert info.value.kind == "empty"


# --- Latest available data and freshness -----------------------------------------------

def test_snapshot_reports_latest_bar_and_change(monkeypatch):
    fake_ticker(monkeypatch, history=good_history(5))
    hist = md.fetch_history("TCS.NS", date(2026, 12, 1), date(2026, 12, 10))
    snap = md.fetch_snapshot("TCS.NS", hist)
    assert snap.latest_price == pytest.approx(104.0)
    assert snap.prev_close == pytest.approx(103.0)
    assert snap.change == pytest.approx(1.0)
    assert snap.last_bar == hist.index[-1].strftime("%d %b %Y")
    assert snap.fetched_at.endswith("UTC")


def test_freshness_distinguishes_latest_from_historical():
    today = date(2026, 12, 27)
    assert md.classify_freshness(date(2026, 12, 24), today) == "latest"
    assert md.classify_freshness(date(2026, 6, 1), today) == "historical"


def test_status_badge_never_says_live_and_always_flags_simulated():
    online = md.DataStatus("online", "latest", "Yahoo", "27 Dec 2026", "now")
    demo = md.DataStatus("demo", "simulated", "Simulated", "27 Dec 2026", "now")
    assert "DELAYED" in online.badge()[0] and "LIVE" not in online.badge()[0].upper().replace("REAL-TIME", "")
    assert "SIMULATED" in demo.badge()[0]


def test_empty_snapshot_never_invents_a_price():
    snap = md.empty_snapshot("TCS.NS")
    assert snap.latest_price is None and snap.change is None


# --- Option expiries and chains ----------------------------------------------------------

def test_no_listed_expiries_is_reported(monkeypatch):
    fake_ticker(monkeypatch, options=[])
    with pytest.raises(md.MarketDataError) as info:
        md.list_expiries("RELIANCE.NS")
    assert info.value.kind == "no_options"
    assert md.expiry_dates("RELIANCE.NS") == []


def test_expiries_returned_when_available(monkeypatch):
    fake_ticker(monkeypatch, options=["2027-01-29", "2027-02-26"])
    assert md.list_expiries("AAPL") == ["2027-01-29", "2027-02-26"]


def test_expiry_lookup_network_failure_is_safe(monkeypatch):
    fake_ticker(monkeypatch, history_exc=ConnectionError("Could not resolve host"))
    assert md.expiry_dates("AAPL") == []


def test_chain_with_both_sides_empty_is_missing_data(monkeypatch):
    class Chain:
        calls = pd.DataFrame()
        puts = pd.DataFrame()
    fake_ticker(monkeypatch, chain=Chain())
    with pytest.raises(md.MarketDataError) as info:
        get_chain("AAPL", "2027-01-29")
    assert info.value.kind == "no_options"


def test_chain_missing_strike_column_is_rejected(monkeypatch):
    class Chain:
        calls = pd.DataFrame({"bid": [1.0]})
        puts = pd.DataFrame({"bid": [1.0]})
    fake_ticker(monkeypatch, chain=Chain())
    with pytest.raises(md.MarketDataError) as info:
        get_chain("AAPL", "2027-01-29")
    assert info.value.kind == "no_options"


def test_chain_network_failure_is_classified(monkeypatch):
    fake_ticker(monkeypatch, chain_exc=ConnectionError("Could not resolve host"))
    with pytest.raises(md.MarketDataError) as info:
        get_chain("AAPL", "2027-01-29")
    assert info.value.kind == "network"


def test_market_premium_prefers_mid_then_last_then_none():
    chain = pd.DataFrame({"strike": [100.0, 105.0], "bid": [4.0, np.nan], "ask": [6.0, np.nan],
                          "lastPrice": [5.2, 1.1]})
    assert market_premium(chain, 100.0) == pytest.approx(5.0)   # bid/ask mid
    assert market_premium(chain, 105.0) == pytest.approx(1.1)   # falls back to last trade
    assert market_premium(chain, 110.0) is None                 # no such strike
    assert market_premium(pd.DataFrame(), 100.0) is None
