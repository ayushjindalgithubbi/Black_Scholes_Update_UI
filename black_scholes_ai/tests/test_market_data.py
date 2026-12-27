from datetime import date

import numpy as np
import pandas as pd
import pytest

from modules import market_data as md
from modules.volatility import annualised_return


def test_normalise_ticker_accepts_nse_and_index_symbols():
    assert md.normalise_ticker(" reliance.ns ") == "RELIANCE.NS"
    assert md.normalise_ticker("^NSEI") == "^NSEI"


@pytest.mark.parametrize("bad", ["", "   ", "TCS INFY", "A/B", "x" * 30])
def test_normalise_ticker_rejects_bad_input(bad):
    with pytest.raises(md.MarketDataError):
        md.normalise_ticker(bad)


def test_date_range_for_known_and_unknown_periods():
    start, end = md.date_range_for("1Y", today=date(2026, 12, 27))
    assert (end - start).days == 367
    with pytest.raises(md.MarketDataError):
        md.date_range_for("10Y")


def test_snapshot_computes_change_from_history_only():
    idx = pd.date_range("2026-01-01", periods=5, freq="B")
    hist = pd.DataFrame({"Open": 1, "High": 1, "Low": 1, "Close": [100, 102, 101, 105, 110], "Volume": [10, 10, 10, 10, 10]}, index=idx)
    snap = md.fetch_snapshot("TEST.NS", hist)
    assert snap.latest_price == 110
    assert snap.change == 5
    assert snap.change_pct == pytest.approx(5 / 105 * 100)
    assert snap.source.startswith("Yahoo")


def test_fetch_history_wraps_provider_failure(monkeypatch):
    class Boom:
        def __init__(self, *a, **k): raise ConnectionError("rate limited")
    monkeypatch.setattr(md.yf, "Ticker", Boom)
    with pytest.raises(md.MarketDataError, match="failed"):
        md.fetch_history("TCS.NS", date(2026, 1, 1), date(2026, 2, 1))


def test_fetch_history_handles_empty_response(monkeypatch):
    class Empty:
        def __init__(self, *a, **k): pass
        def history(self, **k): return pd.DataFrame()
    monkeypatch.setattr(md.yf, "Ticker", Empty)
    with pytest.raises(md.MarketDataError, match="No price history"):
        md.fetch_history("TCS.NS", date(2026, 1, 1), date(2026, 2, 1))


def test_expiry_dates_never_raise(monkeypatch):
    class Broken:
        def __init__(self, *a, **k): raise RuntimeError("down")
    monkeypatch.setattr(md.yf, "Ticker", Broken)
    assert md.expiry_dates("AAPL") == []


def test_annualised_return_from_known_growth():
    # 252 trading-day steps = 1 year; doubling over one year is 100%.
    prices = pd.Series(np.linspace(100, 200, 253))
    assert annualised_return(prices) == pytest.approx(1.0, rel=1e-6)


def test_simulated_history_is_clearly_synthetic_but_well_formed():
    from modules.demo_data import simulated_history
    df = simulated_history(date(2026, 1, 1), date(2026, 6, 30))
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert (df["High"] >= df[["Open", "Close"]].max(axis=1) - 1e-9).all()
    assert (df["Low"] <= df[["Open", "Close"]].min(axis=1) + 1e-9).all()
