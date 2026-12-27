"""The instrument finder as a user meets it: typing, results, every failure, and what happens after choosing."""
import pytest
import requests
import streamlit as st

from modules import instrument_search as search
from tests.app_driver import DEMO, GREEKS, ANALYTICS, OVERVIEW, PAYOFF, PRICING, App


@pytest.fixture(autouse=True)
def empty_caches():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


# --- Searching ---------------------------------------------------------------------------------------------

def test_the_finder_opens_with_starting_points(yahoo):
    app = App().click("open_finder")
    assert "Popular starting points" in app.text and "^NSEI" in app.rows and "RELIANCE.NS" in app.rows
    assert yahoo.count("search") == 0


@pytest.mark.parametrize("query, symbol", [("tesl", "TSLA"), ("TATAMOTORS", "TATAMOTORS.NS"), ("toyota", "7203.T"), ("spdr", "SPY")])
def test_typing_finds_instruments_outside_the_starter_list(yahoo, query, symbol):
    app = App().find(query)
    assert app.rows == [symbol]


def test_each_result_shows_company_ticker_exchange_and_type(yahoo):
    app = App().find("toyota")
    label = app.at.button(key="pick_hit_7203.T").label
    assert "Toyota Motor Corporation" in label and "7203" in label and "Tokyo, Japan" in label and "Stock" in label


def test_results_are_reused_while_the_dialog_stays_open(yahoo):
    app = App().find("tesl").find("toyota").find("tesl")
    assert [r[1] for r in yahoo.requests if r[0] == "search"] == ["tesl", "toyota"]
    assert app.rows == ["TSLA"]


def test_filters_narrow_the_list(yahoo):
    app = App().find("infosys")
    assert app.rows == ["INFY.NS", "INFY"]
    assert app.pick("search_market", "India").rows == ["INFY.NS"]


def test_more_matches_on_request(yahoo):
    app = App().find("in")
    assert len(app.rows) == 7
    app.click("search_more")
    assert len(app.rows) > 7 and yahoo.count("lookup") == 1


# --- Nothing found, and failures ------------------------------------------------------------------------------

def test_no_match_says_so_and_offers_the_exact_symbol(yahoo):
    app = App().find("zzqxvv")
    assert "No match for “zzqxvv”" in app.text and app.rows == []
    app.click("search_exact")
    assert app.at.session_state["instrument"].symbol == "ZZQXVV"
    assert any("unavailable for ZZQXVV" in w.value and "Check the symbol" in w.value for w in app.at.warning)


def test_an_approximate_match_is_labelled(yahoo):
    app = App().find("appel")
    assert app.rows == ["AAPL"] and "closest names" in app.text


def test_network_failure_offers_the_starter_list_and_a_retry(yahoo):
    yahoo.search_fail = requests.ConnectionError("Could not resolve host")
    app = App().find("infosys")
    assert "Search is unavailable" in app.text and app.rows == ["INFY.NS"]
    before = yahoo.count("search")
    app.pick("search_market", None)                       # an unrelated rerun must not repeat the failed request
    assert yahoo.count("search") == before
    yahoo.search_fail = None
    assert app.click("search_retry").rows == ["INFY.NS", "INFY"]


def test_rate_limit_pauses_and_says_for_how_long(yahoo):
    yahoo.search_fail = Exception("Too Many Requests. Rate limited. Try after a while.")
    app = App().find("infosys")
    assert "limiting requests, so search is paused for" in app.text
    assert app.rows == ["INFY.NS"]
    app.find("tesla")
    assert yahoo.count("search") == 1                     # no request while the pause lasts
    assert app.rows == [i.symbol for i in search.STARTERS]


def test_the_app_works_offline_from_the_first_click(no_network):
    app = App().find("infosys")
    assert app.rows == ["INFY.NS"]
    app.click("pick_fallback_INFY.NS")
    assert app.at.session_state["instrument"].symbol == "INFY.NS"
    app.go(PRICING).set("number_input", "pp_spot", 1500.0)
    assert "Theoretical call premium" in app.text and app.params["spot"] == 1500.0


def test_hostile_names_are_shown_as_plain_text(yahoo, monkeypatch):
    from tests import fake_yahoo
    monkeypatch.setitem(fake_yahoo.LISTINGS, "EVIL", ("<script>alert(1)</script> **bold** [x](http://e.vil)", "EQUITY", "NMS", "NASDAQ", "USD", 10.0, 0.2))
    app = App().find("evil")
    label = app.at.button(key="pick_hit_EVIL").label
    assert r"\<script\>" in label and r"\*\*bold\*\*" in label and r"\[x\]\(" in label
    app.click("pick_hit_EVIL")
    blocks = " ".join(b.proto.body for b in app.at.get("html"))
    assert "<script>" not in blocks and "&lt;script&gt;" in blocks


# --- Instruments the model does not fit ----------------------------------------------------------------------------

def test_an_option_contract_cannot_be_selected(yahoo):
    app = App().find("aapl")
    contract = app.at.button(key="pick_hit_AAPL270115C00250000")
    assert contract.disabled and "not an underlying" in app.text


@pytest.mark.parametrize("query, symbol, reason", [("india vix", "^INDIAVIX", "cannot be bought or held"), ("vanguard", "VFIAX", "no listed options")])
def test_chart_only_instruments_keep_their_price_out_of_the_model(yahoo, query, symbol, reason):
    app = App().find(query)
    assert reason in app.text and "chart only" in app.at.button(key=f"pick_hit_{symbol}").label
    app.click(f"pick_hit_{symbol}").go(PRICING)
    assert app.params["spot_source"] == "placeholder" and reason in app.text
    assert "Placeholder, not a quote" in app.text
    assert len(app.go(OVERVIEW).charts) == 4                      # its history can still be charted


@pytest.mark.parametrize("query, symbol, note", [("eur/usd", "EURUSD=X", "Garman-Kohlhagen"), ("gold", "GC=F", "Black-76"), ("bitcoin", "BTC-USD", "365 days")])
def test_usable_instruments_with_a_twist_explain_it(yahoo, query, symbol, note):
    app = App(page=PRICING).choose(query, symbol)
    assert note in app.text and app.params["spot_source"] == "market"


# --- After choosing -----------------------------------------------------------------------------------------------

def test_a_choice_reaches_every_page(yahoo):
    app = App().choose("tesl", "TSLA")
    assert "TSLA" in app.at.query_params["symbol"]
    for page in (OVERVIEW, PRICING, PAYOFF, GREEKS, ANALYTICS):
        app.go(page)
        assert "Tesla, Inc." in app.text and "Nifty" not in app.text, page
        assert app.params["spot"] == pytest.approx(400.0) and app.params["strike"] == pytest.approx(400.0), page
    assert app.at.slider(key="s3_spot").value == pytest.approx(400.0)
    assert app.go(PRICING).at.number_input(key="pp_spot").value == pytest.approx(400.0)
    assert app.go(GREEKS).at.slider(key="gl_spot").value == pytest.approx(400.0)


def test_a_choice_keeps_the_other_parameters(yahoo):
    app = App(page=PRICING)
    app.set("number_input", "sb_rate", 4.25).set("number_input", "sb_div", 0.5).pick("sb_type", "put")
    app.set("selectbox", "pp_volmethod", "manual").set("number_input", "pp_manual_vol", 31.0)
    app.go(ANALYTICS).set("slider", "s3_days", 45)
    app.set("slider", "s3_strike", 26300.0)                       # 5.2% above the index
    app.choose("tesl", "TSLA")
    p = app.params
    assert (p["rate"], p["div"], p["option_type"], p["vol_source"], p["manual_vol"], p["days"]) == (4.25, 0.5, "put", "manual", 31.0, 45)
    assert p["spot"] == pytest.approx(400.0) and p["strike"] == pytest.approx(400 * 26300 / 25000, rel=0.01)


def test_a_price_typed_for_one_instrument_does_not_follow_to_the_next(yahoo):
    app = App(page=PRICING).set("number_input", "pp_spot", 26000.0)
    assert "Entered manually" in app.text
    app.choose("tesl", "TSLA")
    assert app.params["spot"] == pytest.approx(400.0) and app.params["spot_source"] == "market"


def test_a_bookmarked_symbol_opens_directly(yahoo):
    app = App(url={"symbol": "TATAMOTORS.NS", "page": "pricing"})
    assert "Tata Motors Limited" in app.text and "Theoretical call premium" in app.text


@pytest.mark.parametrize("bad", ["BAD TICKER", "", "x" * 80])
def test_a_broken_bookmark_falls_back_to_the_default(yahoo, bad):
    app = App(url={"symbol": bad})
    assert app.at.session_state["instrument"].symbol == "^NSEI"


def test_recent_choices_are_offered_again(yahoo):
    app = App().choose("tesl", "TSLA").choose("toyota", "7203.T").click("open_finder")
    assert app.rows[:2] == ["7203.T", "TSLA"]


# --- Demo mode -------------------------------------------------------------------------------------------------------

def test_demo_mode_offers_only_simulated_instruments_and_stays_offline(yahoo):
    app = App(mode=DEMO)
    yahoo.requests.clear()
    app.click("open_finder")
    assert app.rows == ["DEMO-STOCK", "DEMO-INDEX", "DEMO-GROWTH"]
    app.click("pick_demo_DEMO-INDEX")
    for page in (OVERVIEW, PRICING, PAYOFF, GREEKS, ANALYTICS):
        assert "Simulated index" in app.go(page).text
    assert yahoo.requests == []


def test_switching_modes_keeps_both_choices(yahoo):
    app = App().choose("tesl", "TSLA").mode(DEMO)
    assert "Simulated stock" in app.text and "Tesla" not in app.text
    assert "Tesla, Inc." in app.mode("Online · Yahoo Finance").text
