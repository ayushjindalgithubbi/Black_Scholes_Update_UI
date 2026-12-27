"""Listed options: quotes as reported, volatility solved from prices, and nothing filled in."""
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from modules import black_scholes as bs
from modules import market_data as md
from modules import option_chain as oc
from tests import fake_yahoo

SPOT = fake_yahoo.LISTINGS["AAPL"][5]
EXPIRY = (date.today() + timedelta(days=91)).isoformat()
T = 91 / 365


@pytest.fixture
def chain():
    listed = fake_yahoo.chain("AAPL", EXPIRY)
    return listed.calls, listed.puts


def row(**fields):
    return pd.DataFrame([dict(strike=100.0, bid=np.nan, ask=np.nan, lastPrice=np.nan) | fields])


@pytest.mark.parametrize("fields, expected", [
    (dict(bid=4.0, ask=5.0, lastPrice=9.0), 4.5),        # the midpoint wins over an old trade
    (dict(bid=0.0, ask=5.0, lastPrice=3.0), 3.0),        # one-sided quote: last trade
    (dict(lastPrice=3.0), 3.0),
    (dict(), None),
    (dict(bid=0.0, ask=0.0, lastPrice=0.0), None),
])
def test_observed_premium_uses_only_reported_prices(fields, expected):
    assert oc.market_premium(row(**fields), 100.0) == expected


def test_a_strike_that_is_not_listed_has_no_premium(chain):
    assert oc.market_premium(chain[0], SPOT + 1.23) is None
    assert oc.quote_for(chain[0], SPOT + 1.23) == oc.Quote(None, None, None, None, None, None)
    assert oc.market_premium(None, 100.0) is None


def test_quote_reports_missing_fields_as_missing():
    quote = oc.quote_for(row(lastPrice=3.0, volume=np.nan, openInterest=12, lastTradeDate=pd.Timestamp("2026-12-24 20:59", tz="UTC")), 100.0)
    assert not quote.has_market
    assert quote.activity == "open interest 12" and quote.traded == " on 24 Dec 2026"
    assert oc.quote_for(row(), 100.0).activity == "no volume reported"


def test_smile_recovers_the_volatility_each_price_was_built_from(chain):
    points = oc.implied_smile(*chain, SPOT, T, fake_yahoo.RATE)
    assert len(points) >= 8
    for _, point in points.iterrows():
        assert point["implied"] / 100 == pytest.approx(fake_yahoo.smile_vol(point["strike"], SPOT), abs=1e-4)


def test_smile_uses_only_out_of_the_money_contracts_near_the_price(chain):
    points = oc.implied_smile(*chain, SPOT, T, fake_yahoo.RATE)
    assert (points.loc[points["side"] == "put", "strike"] < SPOT).all()
    assert (points.loc[points["side"] == "call", "strike"] >= SPOT).all()
    assert points["strike"].between(0.7 * SPOT, 1.3 * SPOT).all() and points["strike"].is_monotonic_increasing


def test_smile_skips_wide_spreads_and_impossible_prices(chain):
    calls, puts = (frame.copy() for frame in chain)
    at = calls.index[np.isclose(calls["strike"], SPOT * 1.05)][0]
    above = calls.index[np.isclose(calls["strike"], SPOT * 1.10)][0]
    calls.loc[at, ["bid", "ask"]] = 1.0, 9.0                                  # spread far wider than the value
    calls.loc[above, ["bid", "ask"]] = SPOT * 2, SPOT * 2.01                  # a call cannot cost more than the share
    strikes = oc.implied_smile(calls, puts, SPOT, T, fake_yahoo.RATE)["strike"].to_numpy()
    assert not np.isclose(strikes[:, None], [SPOT * 1.05, SPOT * 1.10]).any()


def test_smile_is_empty_at_expiry_or_without_data(chain):
    assert oc.implied_smile(*chain, SPOT, 0.0, 0.05).empty
    assert oc.implied_smile(chain[0].head(0), chain[1].head(0), SPOT, T, 0.05).empty


@pytest.mark.parametrize("rate, dividend", [(0.045, 0.0), (0.065, 0.012), (0.01, 0.05)])
def test_implied_carry_recovers_rate_minus_dividends(rate, dividend):
    strikes, years = np.arange(80.0, 121.0, 5.0), 0.5
    def side(kind):
        fair = np.array([bs.bs_price(100, k, years, rate, 0.22, dividend, kind) for k in strikes])
        return pd.DataFrame({"strike": strikes, "bid": fair * 0.999, "ask": fair * 1.001, "lastPrice": fair})
    assert oc.implied_carry(side("call"), side("put"), 100.0, years) == pytest.approx(rate - dividend, abs=1e-3)


def test_implied_carry_needs_two_sided_quotes(chain):
    calls, puts = chain[0].assign(bid=0.0), chain[1]
    assert oc.implied_carry(calls, puts, SPOT, T) is None
    assert oc.implied_carry(chain[0], chain[1], SPOT, 0.0) is None
    assert oc.implied_carry(None, puts, SPOT, T) is None


def test_implied_carry_matches_the_forward_in_the_fake_market(chain):
    carry = oc.implied_carry(*chain, SPOT, T)
    assert SPOT * math.exp(carry * T) == pytest.approx(SPOT * math.exp(fake_yahoo.RATE * T), rel=2e-3)


# --- "No options" and "request refused" look the same in yfinance ------------------------------------------

def test_no_options_is_reported_when_yahoo_really_answered(yahoo):
    with pytest.raises(md.MarketDataError) as info:
        md.list_expiries("^NSEI")
    assert info.value.kind == "no_options"


def test_a_refused_request_is_not_mistaken_for_no_options(yahoo):
    """Seen live: Yahoo answers 401 "Invalid Crumb" and yfinance returns an empty list of expiries for AAPL."""
    yahoo.refuse_options = True
    with pytest.raises(md.MarketDataError) as info:
        md.list_expiries("AAPL")
    assert info.value.kind == "refused" and yahoo.count("expiries") == 1          # asking again at once would not help


@pytest.mark.parametrize("underlying, kind", [({}, "refused"), ({"symbol": "AAPL"}, "unknown")])
def test_a_missing_expiry_is_told_apart_from_a_refused_chain(monkeypatch, underlying, kind):
    class Ticker:
        def __init__(self, symbol):
            self._underlying = underlying

        def option_chain(self, expiry):
            raise ValueError("Expiration `2027-01-15` cannot be found. Available expirations are: []")

    monkeypatch.setattr(oc.yf, "Ticker", Ticker)
    with pytest.raises(md.MarketDataError) as info:
        oc.get_chain("AAPL", "2027-01-15")
    assert info.value.kind == kind
