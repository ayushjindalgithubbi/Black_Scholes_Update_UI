"""Which instruments the model may price, and whether their prices are usable."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from modules import instruments as ins


def make(symbol="X", quote_type="EQUITY", **extra):
    return ins.Instrument(symbol, "Example", quote_type, **extra)


@pytest.mark.parametrize("quote_type, level, priceable", [
    ("EQUITY", ins.SUPPORTED, True), ("ETF", ins.SUPPORTED, True), ("INDEX", ins.SUPPORTED, True),
    ("CURRENCY", ins.ADJUST, True), ("FUTURE", ins.ADJUST, True), ("CRYPTOCURRENCY", ins.ADJUST, True),
    ("MUTUALFUND", ins.VIEW_ONLY, False), ("MONEYMARKET", ins.VIEW_ONLY, False), ("OPTION", ins.BLOCKED, False),
    ("", ins.VIEW_ONLY, False), ("SOMETHING_NEW", ins.VIEW_ONLY, False),
])
def test_every_type_has_a_verdict_and_a_reason(quote_type, level, priceable):
    instrument = make(quote_type=quote_type)
    assert (instrument.level, instrument.priceable) == (level, priceable)
    assert instrument.note.endswith(".")


@pytest.mark.parametrize("symbol", ["^VIX", "^INDIAVIX", "^TNX"])
def test_volatility_and_rate_indices_are_not_model_underlyings(symbol):
    instrument = make(symbol, "INDEX")
    assert not instrument.priceable
    assert "index" in instrument.note


def test_only_crypto_annualises_on_calendar_days():
    assert make(quote_type="CRYPTOCURRENCY").periods_per_year == 365
    assert {make(quote_type=t).periods_per_year for t in ("EQUITY", "ETF", "INDEX", "CURRENCY", "FUTURE")} == {252}


def test_rows_from_both_yahoo_endpoints_are_understood():
    from_search = ins.from_yahoo({"symbol": "INFY.NS", "shortname": "INFOSYS LTD", "longname": "Infosys  Limited", "quoteType": "EQUITY", "exchange": "NSI"})
    from_lookup = ins.from_yahoo({"symbol": "INFY.NS", "shortName": "INFOSYS LTD", "quoteType": "equity", "exchange": "NSI"})
    assert from_search == ins.Instrument("INFY.NS", "Infosys Limited", "EQUITY", "NSE", "India")
    assert (from_lookup.quote_type, from_lookup.name) == ("EQUITY", "INFOSYS LTD")


def test_a_row_without_a_symbol_is_dropped_and_missing_fields_stay_missing():
    assert ins.from_yahoo({"shortname": "Nameless"}) is None
    bare = ins.from_yahoo({"symbol": "ABC"})
    assert (bare.name, bare.quote_type, bare.exchange, bare.priceable) == ("ABC", "", "", False)


def test_unknown_exchanges_fall_back_to_the_name_yahoo_sends():
    assert ins.exchange_name("XYZ", "Reykjavik") == ("Reykjavik", "")
    assert ins.exchange_name("XYZ") == ("XYZ", "")
    assert ins.exchange_name(None) == ("", "")


@pytest.mark.parametrize("exchange, country, shown", [("NSE", "India", "NSE, India"), ("Hong Kong", "Hong Kong", "Hong Kong"), ("NSE", "", "NSE"), ("", "", "")])
def test_venue_never_repeats_itself(exchange, country, shown):
    assert make(exchange=exchange, country=country).venue == shown


def test_chart_metadata_fills_gaps_but_keeps_a_known_name():
    typed_in = ins.with_metadata(ins.Instrument("INFY.NS", "INFY.NS"), {"longName": "Infosys Limited", "instrumentType": "EQUITY", "exchangeName": "NSI", "currency": "INR"})
    assert typed_in == ins.Instrument("INFY.NS", "Infosys Limited", "EQUITY", "NSE", "India", "INR")
    starter = ins.with_metadata(ins.Instrument("^NSEI", "Nifty 50 Index", "INDEX", "NSE", "India"), {"longName": "NIFTY 50", "currency": "INR"})
    assert (starter.name, starter.quote_type, starter.currency) == ("Nifty 50 Index", "INDEX", "INR")
    assert ins.with_metadata(starter, {}) is starter


# --- Prices ---------------------------------------------------------------------------------------

def bars(closes, end="2026-12-24"):
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range(end=end, periods=len(closes)))


TODAY = date(2026, 12, 27)


def test_a_normal_history_is_usable_without_remarks():
    assert ins.check_prices(bars([100.0] * 30), TODAY) == ins.PriceCheck(True)


@pytest.mark.parametrize("last", [0.0, -37.63, np.nan, np.inf])
def test_a_price_the_model_cannot_take_is_refused(last):
    """Not hypothetical: WTI crude futures closed at -37.63 on 20 April 2020."""
    check = ins.check_prices(bars([50.0] * 30 + [last]), TODAY)
    assert not check.usable and check.problems


@pytest.mark.parametrize("history", [None, pd.DataFrame({"Close": []})])
def test_missing_history_is_not_usable(history):
    assert not ins.check_prices(history).usable


def test_stale_and_short_histories_are_usable_with_a_caution():
    stale = ins.check_prices(bars([10.0] * 40, end="2026-06-01"), TODAY)
    assert stale.usable and "days old" in stale.problems[0]
    short = ins.check_prices(bars([10.0] * 5), TODAY)
    assert short.usable and "5 daily bars" in short.problems[0]
