"""Every page with market data, and the controls on it: parameters stay in step, charts follow, nothing is mislabelled."""
from datetime import date, timedelta

import numpy as np
import pytest
import requests
import streamlit as st

from modules import black_scholes as bs
from modules import payoff as pay
from modules.greeks import GREEK_INFO
from tests import fake_yahoo
from tests.app_driver import ANALYTICS, DEMO, GREEKS, ONLINE, OVERVIEW, PAGES, PAYOFF, PRICING, App


@pytest.fixture(autouse=True)
def empty_caches():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


AAPL = {"symbol": "AAPL"}


# --- Rendering ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", [ONLINE, DEMO])
@pytest.mark.parametrize("page, charts", [(OVERVIEW, 4), (PRICING, 1), (PAYOFF, 1), (GREEKS, 2), (ANALYTICS, 1)])
def test_every_page_draws_its_charts(yahoo, page, charts, mode):
    app = App(page=page, mode=mode)
    assert len(app.charts) == charts and len(app.at.warning) == 0 and len(app.at.error) == 0
    assert ("SIMULATED" in app.text) == (mode == DEMO)
    assert ("Delayed daily bar" in app.text) == (mode == ONLINE)
    for chart in app.charts:
        assert chart["figure"]["layout"]["paper_bgcolor"] == "#FFFFFF" and chart["info"]["alt"]
    if mode == DEMO and page == OVERVIEW:
        assert all("Simulated" in chart["info"]["source"] and "simulated" in chart["info"]["filename"] for chart in app.charts)


@pytest.mark.parametrize("page", PAGES)
def test_pages_can_be_linked(yahoo, page):
    from components.sidebar import PAGE_LINKS
    app = App(url={"page": PAGE_LINKS[page]})
    assert app.at.session_state["page"] == page


def test_yahoo_prices_are_never_called_live(yahoo):
    for page in PAGES:
        text = App(page=page).text.lower()
        assert "never real-time" in text and "live price" not in text


@pytest.mark.parametrize("page", PAGES)
def test_the_native_chart_fallback_draws_every_page(yahoo, monkeypatch, page):
    monkeypatch.setenv("CHART_RENDERER", "native")
    app = App(page=page, url=AAPL)
    assert app.charts == [] and len(app.at.get("plotly_chart")) >= 1


@pytest.mark.parametrize("period", ["1M", "3M", "6M", "2Y", "5Y"])
def test_every_period_works_on_the_overview(yahoo, period):
    app = App().pick("period", period)
    assert len(app.charts) == 4 and "Period return" in app.text


def test_periods_up_to_two_years_share_one_download(yahoo):
    app = App()
    for period in ("1M", "6M", "2Y"):
        app.pick("period", period)
    assert yahoo.count("history") == 1


def test_custom_dates(yahoo):
    app = App().pick("period", "Custom")
    app.set("date_input", "d_from", date.today() - timedelta(days=100))
    assert "Period return" in app.text and len(app.at.warning) == 0
    app.set("date_input", "d_to", date.today() - timedelta(days=200))
    assert any("The end date must be after the start date" in w.value for w in app.at.warning)


@pytest.mark.parametrize("window", [30, 60, 90, 252])
def test_rolling_windows_have_enough_history_for_a_one_year_chart(yahoo, window):
    app = App().pick("mo_window", window)
    line = next(c for c in app.charts if "rolling" in c["info"]["filename"])["figure"]["data"][0]
    assert line["name"] == f"{window} days" and "Not enough history" not in app.text


# --- When Yahoo fails ---------------------------------------------------------------------------------------------

def test_a_failed_download_is_explained_and_can_be_retried(yahoo):
    yahoo.fail = requests.ConnectionError("Could not resolve host")
    app = App()
    tries = yahoo.count("history")
    assert "Market data unavailable for ^NSEI" in app.text and "could not be reached" in app.text
    assert "No price history is loaded" in app.text and app.charts == []
    app.go(PRICING).go(OVERVIEW)
    assert yahoo.count("history") == tries                       # moving around does not hammer Yahoo
    yahoo.fail = None
    app.click("data_retry")
    assert len(app.charts) == 4 and len(app.at.warning) == 0


def test_the_demo_is_one_click_away_when_yahoo_fails(yahoo):
    yahoo.fail = Exception("Too Many Requests")
    app = App()
    assert "rate-limiting requests" in app.text
    assert "Simulated stock" in app.click("data_demo").text


# --- Parameters stay in step ----------------------------------------------------------------------------------------

def test_a_slider_on_one_page_moves_every_page(yahoo):
    app = App(page=ANALYTICS)
    app.set("slider", "s3_spot", 26000.0).set("slider", "s3_strike", 24500.0).set("slider", "s3_days", 30).set("slider", "s3_sigma_pct", 21.5)
    app.go(PRICING)
    assert app.at.number_input(key="pp_spot").value == 26000.0 and app.at.number_input(key="pp_strike").value == 24500.0
    assert app.at.date_input(key="pp_expiry").value == date.today() + timedelta(days=30)
    assert app.at.selectbox(key="pp_volmethod").value == "manual" and app.at.number_input(key="pp_manual_vol").value == 21.5
    expected = bs.bs_price(26000, 24500, 30 / 365, 0.065, 0.215, 0.0, "call")
    assert f"{expected:,.2f}" in app.text


def test_rates_and_option_type_are_shared_with_the_sidebar_both_ways(yahoo):
    app = App(page=ANALYTICS).set("slider", "s3_rate", 5.0).set("slider", "s3_div", 1.25)
    assert app.at.number_input(key="sb_rate").value == 5.0 and app.at.number_input(key="sb_div").value == 1.25
    app.pick("sb_type", "put").set("number_input", "sb_rate", 3.0)
    assert app.at.slider(key="s3_rate").value == 3.0 and "Put premium" in app.text


def test_parameters_survive_a_trip_through_pages_that_do_not_show_them(yahoo):
    app = App(page=PRICING).set("number_input", "pp_strike", 26000.0)
    for page in (OVERVIEW, GREEKS, OVERVIEW, PRICING):
        app.go(page)
    assert app.at.number_input(key="pp_strike").value == 26000.0


def test_page_settings_are_still_there_after_visiting_another_page(yahoo):
    app = App(page=OVERVIEW).pick("mo_kind", "Candles").pick("mo_ma", [20]).set("toggle", "mo_volume", False)
    app.go(ANALYTICS).pick("s3_stage", "Greeks").pick("s3_greek", "vega")
    app.go(PAYOFF).click("pf_pick_long_strangle").set("number_input", "pf_units", 75).set("slider", "pf_span", (-50, 40))
    app.go(GREEKS).pick("gl_view", "Volatility analysis").go(OVERVIEW)
    kinds = [t["type"] for t in app.charts[0]["figure"]["data"]]
    assert kinds == ["candlestick", "scatter"]
    assert "Vega surface" in [c["info"]["title"] for c in app.go(ANALYTICS).charts]
    app.go(PAYOFF)
    assert app.at.number_input(key="pf_units").value == 75 and app.at.slider(key="pf_span").value == (-50, 40) and "Long strangle" in app.charts[0]["info"]["title"]
    assert len(app.go(GREEKS).charts) == 3


def test_a_premium_typed_for_one_contract_never_reaches_another(yahoo):
    app = App(page=PRICING).set("number_input", "pp_observed_^NSEI_call", 900.0)
    assert "Entered manually" in app.text
    assert "Observed premium" not in app.pick("sb_type", "put").text                       # a call premium says nothing about the put
    assert "Observed premium" in app.pick("sb_type", "call").text                          # and it is still there for the call
    app.choose("tata mot", "TATAMOTORS.NS")
    assert "Observed premium" not in app.text


def test_reset_returns_to_the_market(yahoo):
    app = App(page=ANALYTICS).set("slider", "s3_spot", 30000.0).set("slider", "s3_sigma_pct", 60.0).set("slider", "s3_days", 10)
    p = app.click("s3_reset").params
    assert (p["spot"], p["strike"], p["days"], p["vol_source"], p["spot_source"]) == (25000.0, 25000.0, 90, "hist60", "market")


def test_historical_volatility_says_how_much_data_it_used(yahoo):
    app = App(page=PRICING)
    assert "Last 60 daily returns, annualised on 252 days" in app.text
    assert "Last 252 daily returns" in app.set("selectbox", "pp_volmethod", "hist252").text


# --- Pricing page -----------------------------------------------------------------------------------------------------

def test_expiry_day_and_zero_volatility_are_handled(yahoo):
    app = App(page=PRICING).set("date_input", "pp_expiry", date.today())
    assert "Not applicable" in app.text and "Fail" not in app.text
    app.set("selectbox", "pp_volmethod", "manual").set("number_input", "pp_manual_vol", 0.0)
    for page in (PAYOFF, GREEKS, ANALYTICS):
        app.go(page)


def test_listed_options_are_compared_like_for_like(yahoo):
    """The fake market is priced at a 26% at-the-money volatility and a 4.5% rate, so the solver must find 26%."""
    app = App(page=PRICING, url=AAPL).set("number_input", "sb_rate", 4.5)
    assert "Observed premium" in app.text and "Bid-ask midpoint" in app.text and "Theoretical, same contract" in app.text
    assert "Implied volatility 26.00%" in app.text
    assert "Your rate may not fit" not in app.text and len(app.charts) == 2


def test_a_rate_from_the_wrong_market_is_pointed_out(yahoo):
    app = App(page=PRICING, url=AAPL).set("number_input", "sb_rate", 9.0)
    assert "Your rate may not fit this market" in app.text
    app.click("pp_rate")
    assert app.at.number_input(key="sb_rate").value == pytest.approx(4.5, abs=0.2) and "Your rate may not fit" not in app.text


def test_adopting_a_listed_contract_copies_its_terms(yahoo):
    app = App(page=PRICING, url=AAPL)
    expiry = fake_yahoo.expiries()[1]
    app.set("selectbox", "pp_expiry_AAPL_90", expiry).set("selectbox", f"pp_strike_AAPL_{expiry}_call_250.0", 275.0).click("pp_adopt")
    assert app.params["strike"] == 275.0 and app.params["days"] == 35


def test_no_listed_options_leads_to_manual_entry_with_an_implied_volatility(yahoo):
    app = App(page=PRICING)
    assert "lists no options for ^NSEI" in app.text
    fair = bs.bs_price(25000, 25000, 90 / 365, 0.065, 0.19, 0.0)
    app.set("number_input", "pp_observed_^NSEI_call", round(fair, 2))
    assert "Entered manually" in app.text and "Implied volatility 19.00%" in app.text


def test_a_refused_options_request_is_not_reported_as_no_options(yahoo):
    yahoo.refuse_options = True
    app = App(page=PRICING, url=AAPL)
    assert "Listed options are unavailable right now" in app.text and "lists no options" not in app.text
    yahoo.refuse_options = False
    assert "Observed premium" in app.click("pp_retry").text


def test_an_impossible_premium_gets_no_implied_volatility(yahoo):
    app = App(page=PRICING).set("number_input", "pp_observed_^NSEI_call", 90000.0)
    assert "No solution" in app.text and "no-arbitrage" in app.text


def test_demo_mode_never_shows_an_observed_premium(yahoo):
    app = App(page=PRICING, mode=DEMO)
    assert "no market option prices" in app.text and "Observed premium" not in app.text
    assert "Simulated close" in app.text


# --- Payoff simulator ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", pay.TEMPLATES)
def test_every_strategy_draws_and_reports_its_limits(yahoo, key):
    app = App(page=PAYOFF).click(f"pf_pick_{key}")
    template = pay.TEMPLATES[key]
    assert template.summary in app.text and "Maximum profit" in app.text and "Break-even" in app.text
    app.set("number_input", "pf_units", 75)
    figure = app.charts[0]["figure"]
    assert [t["name"] for t in figure["data"] if t.get("name")][:3] == ["Model value today", "At expiry", "Break-even"]
    has_unlimited = "Unlimited" in app.text
    assert has_unlimited == (key in {"long_call", "short_call", "protective_put", "long_straddle", "long_strangle"})


def test_own_premiums_replace_model_premiums(yahoo):
    app = App(page=PAYOFF).pick("pf_basis", "My own price")
    app.set("number_input", "pf_own_^NSEI_long_call_call_25000", 1000.0)
    assert "Premium paid 1,000.00" in app.text and "26,000.00" in app.text          # break-even = strike + premium


def test_crossed_strikes_are_explained(yahoo):
    app = App(page=PAYOFF).click("pf_pick_bull_call_spread").set("number_input", "pf_strike_0", 30000.0)
    assert "The lower strike must be below the higher strike" in app.text and app.charts == []


def test_moving_forward_in_time_changes_only_the_model_line(yahoo):
    app = App(page=PAYOFF)
    before = app.charts[0]["figure"]["data"]
    after = app.set("slider", "pf_passed_90", 60).charts[0]["figure"]["data"]
    assert after[2]["name"] == "Model value in 60 days" and before[3]["y"] == after[3]["y"] and before[2]["y"] != after[2]["y"]


# --- Greeks and volatility ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("against", ["spot", "sigma", "days", "rate"])
def test_every_greek_can_be_explored(yahoo, against):
    app = App(page=GREEKS).pick("gl_against", against)
    for name in GREEK_INFO:
        app.pick("gl_greek", name)
        assert GREEK_INFO[name].definition in app.text and len(app.charts) == 2
    app.pick("gl_second", "Time to expiry")


def test_volatility_view(yahoo):
    app = App(page=GREEKS).pick("gl_view", "Volatility analysis")
    assert len(app.charts) == 3 and "Parkinson" in app.text and "EWMA" in app.text and "20-day percentile" in app.text
    app.pick("gl_windows", [30, 90])
    assert {t["name"] for t in app.charts[0]["figure"]["data"]} == {"30 days", "90 days"}


def test_volatility_view_without_prices(no_network):
    app = App(page=GREEKS).pick("gl_view", "Volatility analysis")
    assert "needs price history" in app.text


def test_crypto_volatility_uses_calendar_days_on_every_page(yahoo):
    app = App(url={"symbol": "BTC-USD"})
    assert "annualised on 365 days" in app.text
    assert "annualised on 365 days" in app.go(PRICING).text


# --- 3D page --------------------------------------------------------------------------------------------------------------------

def surface(app):
    return next(t for t in app.charts[0]["figure"]["data"] if t["type"] == "surface")


def test_all_surfaces_and_greeks_draw(yahoo):
    app, seen = App(page=ANALYTICS), []
    for stage in ("Price and volatility", "Time and volatility", "Strike and price"):
        seen.append(surface(app.pick("s3_stage", stage))["z"]["bdata"])
    app.pick("s3_stage", "Greeks")
    for name in GREEK_INFO:
        seen.append(surface(app.pick("s3_greek", name))["z"]["bdata"])
    assert len(set(seen)) == 8


def test_sliders_redraw_the_surface_without_loading_prices_again(yahoo):
    app = App(page=ANALYTICS)
    before, downloads = surface(app)["z"]["bdata"], yahoo.count("history")
    app.set("slider", "s3_sigma_pct", 45.0)
    assert surface(app)["z"]["bdata"] != before and yahoo.count("history") == downloads


def test_playback_is_offered_where_time_can_run(yahoo):
    app = App(page=ANALYTICS).set("toggle", "s3_play", True)
    film = app.charts[0]["playback"]
    assert film["values"][0] == 90 and film["values"][-1] == 0 and len(film["z"]) == len(film["values"])
    app.pick("s3_stage", "Time and volatility")
    assert "playback" not in app.charts[0] and app.at.toggle(key="s3_play").disabled


# --- Assistant --------------------------------------------------------------------------------------------------------------------

def test_a_suggested_question_is_answered_from_the_engine(yahoo, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = App(page=ANALYTICS)
    app.click("ask_1")
    assert "What do the Greeks say here?" in app.text and "Engine summary, based on S 25,000.00" in app.text
    assert "Vega" in app.text and "not investment advice" in app.text
    app.click("chat_clear")
    assert app.at.session_state["chat"] == []


def test_a_typed_question_keeps_the_conversation(yahoo, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = App(page=ANALYTICS)
    app.at.chat_input[0].set_value("Should I buy this call?").run()
    app.at.chat_input[0].set_value("What is the break-even?").run()
    assert not app.at.exception
    chat = app.at.session_state["chat"]
    assert [m["role"] for m in chat] == ["user", "assistant", "user", "assistant"]
    assert "cannot tell you whether to buy" in chat[1]["text"]


@pytest.mark.parametrize("key", [None, "test-key-value"])
def test_the_app_never_mentions_an_api_key(yahoo, monkeypatch, key):
    """The assistant works without a key, so readers are not asked for one. With a key it simply writes better answers."""
    from tests.test_ai_numbers import Script
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    if key:
        monkeypatch.setenv("ANTHROPIC_API_KEY", key)
        Script(monkeypatch, "All of this premium is time value.")
    app = App(page=ANALYTICS).click("ask_0")
    for word in ("api key", "anthropic", "template mode", "test-key-value"):
        assert word not in app.text.lower()
    assert ("Written by Claude, numbers checked" if key else "Engine summary") in app.text


def test_replies_from_the_language_model_are_checked_before_they_appear(yahoo, monkeypatch):
    from tests.test_ai_numbers import Script
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-value")
    Script(monkeypatch, "It will hit 31,415.", "It will hit 31,415 for sure.")
    app = App(page=ANALYTICS).click("ask_0")
    assert "31,415" not in app.text and "did not produce" in app.text and "test-key-value" not in app.text


# --- The simulated instruments -------------------------------------------------------------------------------------------------------

def test_the_simulated_price_does_not_jump_with_the_period(yahoo):
    app, prices = App(mode=DEMO), set()
    for period in ("1M", "1Y", "5Y"):
        app.pick("period", period)
        prices.add(round(app.params["spot"], 6))
    assert len(prices) == 1 and np.isfinite(prices.pop())
