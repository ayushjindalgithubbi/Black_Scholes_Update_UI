"""Finding instruments: by ticker, by name, in India, the US and elsewhere, and every way it can fail."""
import pandas as pd
import pytest
import requests
import streamlit as st

from components import data_cache
from modules import instrument_search as search
from modules import market_data as md
from modules.instruments import BLOCKED


@pytest.fixture(autouse=True)
def empty_caches():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def symbols(result):
    return [i.symbol for i in result.instruments]


# --- Finding things -------------------------------------------------------------------------------

@pytest.mark.parametrize("query, first", [
    ("TSLA", "TSLA"), ("tsla", "TSLA"),                     # ticker, any case
    ("Tesla", "TSLA"), ("tesl", "TSLA"),                    # name, partial name
    ("tata mot", "TATAMOTORS.NS"),                          # Indian company, partial name
    ("Apple", "AAPL"),                                      # US company
    ("Toyota", "7203.T"),                                   # neither India nor the US
    ("SPY", "SPY"), ("nifty", "^NSEI"), ("bitcoin", "BTC-USD"),
])
def test_finds_instruments_by_ticker_and_by_name(yahoo, query, first):
    result = search.search_instruments(query)
    assert symbols(result)[0] == first
    assert not result.approximate


def test_nothing_is_limited_to_the_starter_list(yahoo):
    starters = {i.symbol for i in search.STARTERS}
    assert {"TSLA", "TATAMOTORS.NS", "7203.T", "SPY"}.isdisjoint(starters)


def test_results_carry_what_the_finder_shows(yahoo):
    infosys = search.search_instruments("infosys").instruments[0]
    assert (infosys.name, infosys.symbol, infosys.venue, infosys.type_label) == ("Infosys Limited", "INFY.NS", "NSE, India", "Stock")


def test_an_exact_ticker_comes_first_even_if_yahoo_ranks_it_lower(yahoo):
    assert symbols(search.search_instruments("INFY")) == ["INFY", "INFY.NS"]


def test_symbols_with_special_characters_work(yahoo):
    assert symbols(search.search_instruments("M&M"))[0] == "M&M.NS"
    assert symbols(search.search_instruments("^NSEI"))[0] == "^NSEI"


def test_no_match_returns_nothing_instead_of_inventing_a_result(yahoo):
    result = search.search_instruments("zzqxvv")
    assert result.instruments == () and not result.approximate
    assert [r[0] for r in yahoo.requests] == ["search", "search"]       # the plain query, then one fuzzy try


def test_a_typo_is_answered_but_marked_as_approximate(yahoo):
    result = search.search_instruments("appel")
    assert symbols(result) == ["AAPL"] and result.approximate


@pytest.mark.parametrize("query", ["", " ", "x", None])
def test_too_short_a_query_makes_no_request(yahoo, query):
    assert search.search_instruments(query).instruments == ()
    assert yahoo.requests == []


def test_queries_are_tidied_before_they_are_sent(yahoo):
    search.search_instruments("  tata \n  motors \x00")
    assert yahoo.requests[0][1] == "tata motors"
    assert len(search.clean_query("a" * 500)) == search.MAX_QUERY_LENGTH


# --- Filters and longer lists ---------------------------------------------------------------------

def test_market_filter(yahoo):
    assert symbols(search.search_instruments("infosys", market="India")) == ["INFY.NS"]
    assert symbols(search.search_instruments("infosys", market="United States")) == ["INFY"]


def test_type_filter_asks_yahoo_for_that_type(yahoo):
    result = search.search_instruments("s&p", type_filter="Indices")
    assert symbols(result) == ["^BSESN"]
    assert ("lookup", "s&p", "get_index") in yahoo.requests
    assert symbols(search.search_instruments("s&p", type_filter="ETFs")) == ["SPY"]


@pytest.mark.parametrize("label", search.TYPE_FILTERS)
def test_every_type_filter_uses_a_method_yfinance_has(label):
    import yfinance as yf
    assert callable(getattr(yf.Lookup, search.TYPE_FILTERS[label][1]))


def test_asking_for_more_adds_lookup_results_without_duplicates(yahoo):
    plain, broad = search.search_instruments("in"), search.search_instruments("in", broad=True)
    assert len(plain.instruments) == 7 and not plain.broad           # Yahoo's search stops at seven
    assert len(broad.instruments) > 7 and broad.broad
    assert len(symbols(broad)) == len(set(symbols(broad)))
    assert set(symbols(plain)) <= set(symbols(broad))


def test_a_lookup_row_without_a_name_shows_its_symbol(yahoo):
    """Yahoo leaves some names empty. NaN must not reach the screen as a company called 'nan'."""
    result = search.search_instruments("toyota", broad=True, type_filter="Stocks")
    assert all(i.name and i.name.lower() != "nan" for i in result.instruments)
    parsed = search._lookup("bitcoin", None)
    assert parsed[0].name == "BTC-USD"


@pytest.mark.parametrize("bad", [dict(type_filter="Bonds"), dict(market="Mars")])
def test_unknown_filters_are_a_programming_error(yahoo, bad):
    with pytest.raises(ValueError):
        search.search_instruments("apple", **bad)


# --- Unsupported instruments ----------------------------------------------------------------------

def test_option_contracts_are_listed_last_and_cannot_be_used(yahoo):
    found = search.search_instruments("aapl").instruments
    assert found[0].symbol == "AAPL"
    assert found[-1].level == BLOCKED and "not an underlying" in found[-1].note


def test_unsupported_instruments_are_found_but_flagged(yahoo):
    fund = search.search_instruments("vanguard 500").instruments[0]
    vix = search.search_instruments("india vix").instruments[0]
    assert not fund.priceable and "no listed options" in fund.note
    assert not vix.priceable and "cannot be bought or held" in vix.note


@pytest.mark.parametrize("rows", [None, [], [None], ["text"], [{}], [{"symbol": None}], [{"symbol": "  "}]])
def test_malformed_answers_are_ignored(rows):
    assert search._parse(rows) == []


# --- Failures --------------------------------------------------------------------------------------

def test_network_failure_is_reported_after_a_bounded_number_of_tries(yahoo):
    yahoo.fail = requests.ConnectionError("Could not resolve host: query2.finance.yahoo.com")
    with pytest.raises(md.MarketDataError) as info:
        search.search_instruments("apple")
    assert info.value.kind == "network"
    assert yahoo.count("search") == search.SEARCH_ATTEMPTS


def test_timeout_is_reported(yahoo):
    yahoo.fail = requests.Timeout("timed out")
    with pytest.raises(md.MarketDataError) as info:
        search.search_instruments("apple")
    assert info.value.kind == "timeout"


def test_a_rate_limit_is_not_retried_and_pauses_every_search(yahoo, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(search.COOLDOWN, "_clock", lambda: clock[0])
    yahoo.fail = Exception("Too Many Requests. Rate limited. Try after a while.")
    with pytest.raises(md.MarketDataError) as info:
        search.search_instruments("apple")
    assert info.value.kind == "rate_limited" and yahoo.count("search") == 1

    yahoo.fail = None                                    # Yahoo has recovered, but the pause still holds
    with pytest.raises(md.MarketDataError):
        search.search_instruments("tesla")
    assert yahoo.count("search") == 1
    assert 0 < search.COOLDOWN.remaining() <= search.COOLDOWN_SECONDS

    clock[0] += search.COOLDOWN_SECONDS + 1
    assert symbols(search.search_instruments("tesla")) == ["TSLA"]


def test_the_real_yfinance_rate_limit_error_is_recognised():
    from yfinance.exceptions import YFRateLimitError
    assert md._classify(YFRateLimitError()) == "rate_limited"


# --- Starter list: the fallback when Yahoo cannot be searched ---------------------------------------

def test_starters_need_no_network(no_network):
    assert [i.symbol for i in search.match_starters("tata")] == ["TCS.NS"]
    assert [i.symbol for i in search.match_starters("bank ns")] == ["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS"]
    assert search.match_starters("tesla") == []


def test_starters_are_the_original_instruments():
    assert [i.symbol for i in search.STARTERS] == list(md.STOCK_UNIVERSE.values())
    assert all(i.priceable and i.venue for i in search.STARTERS)


@pytest.mark.parametrize("text, symbol", [(" infy.ns ", "INFY.NS"), ("^nsei", "^NSEI"), ("eurusd=x", "EURUSD=X"), ("BAD TICKER", None), ("", None), ("<b>", "<B>")])
def test_typed_symbols_are_checked_before_use(text, symbol):
    assert search.as_symbol(text) == symbol


# --- Cache ------------------------------------------------------------------------------------------

def test_repeating_a_search_does_not_ask_yahoo_again(yahoo):
    first = data_cache.find_instruments("apple", None, None, False)
    again = data_cache.find_instruments("apple", None, None, False)
    assert first == again and yahoo.count("search") == 1
    data_cache.find_instruments("apple", None, "India", False)            # another filter is another question
    assert yahoo.count("search") > 1


def test_failed_searches_are_not_cached(yahoo):
    yahoo.fail = requests.ConnectionError("connection reset")
    with pytest.raises(md.MarketDataError):
        data_cache.find_instruments("apple", None, None, False)
    yahoo.fail = None
    assert data_cache.find_instruments("apple", None, None, False).instruments


def test_no_match_is_cached_too(yahoo):
    data_cache.find_instruments("zzqxvv", None, None, False)
    before = len(yahoo.requests)
    data_cache.find_instruments("zzqxvv", None, None, False)
    assert len(yahoo.requests) == before


def test_cached_answers_expire():
    """The lifetime is set on the function itself, so a stale answer cannot outlive it."""
    ttl = {fn.__name__: fn._info.ttl for fn in (data_cache.find_instruments, data_cache.load_prices, data_cache.load_chain, data_cache.load_expiries)}
    assert ttl == {"find_instruments": data_cache.SEARCH_TTL, "load_prices": data_cache.CACHE_TTL, "load_chain": data_cache.CACHE_TTL, "load_expiries": data_cache.CACHE_TTL}


def test_lookup_frames_may_be_empty(monkeypatch):
    import yfinance as yf

    class Empty:
        def __init__(self, *a, **k):
            pass

        def get_all(self, count):
            return pd.DataFrame()

    monkeypatch.setattr(yf, "Lookup", Empty)
    assert search._lookup("anything", None) == []
