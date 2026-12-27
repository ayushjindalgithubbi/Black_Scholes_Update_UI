"""Navigation, instrument, data settings and the model inputs that apply on every page."""
from __future__ import annotations

import html
from dataclasses import dataclass
from datetime import date, timedelta

import streamlit as st

from components import state
from components.context import DEMO, ONLINE, MarketContext
from components.layout import brand
from components.search_dialog import open_finder, selected
from modules import market_data as md
from modules.instruments import ADJUST, SUPPORTED, Instrument

OVERVIEW, PRICING, PAYOFF = "Market Overview", "Black–Scholes Pricing", "Payoff Simulator"
GREEKS, ANALYTICS = "Greeks & Volatility Lab", "3D Analytics & AI Research"
PAGE_ICONS = {OVERVIEW: "candlestick_chart", PRICING: "function", PAYOFF: "stacked_line_chart", GREEKS: "ssid_chart", ANALYTICS: "deployed_code"}
PAGE_LINKS = {OVERVIEW: "overview", PRICING: "pricing", PAYOFF: "payoffs", GREEKS: "greeks", ANALYTICS: "3d"}     # ?page=pricing
PAGES = list(PAGE_ICONS)
WIDTH = 312
MODE_LABELS = {ONLINE: "Yahoo Finance", DEMO: "Offline demo"}
PERIODS = ["1M", "3M", "6M", "1Y", "2Y", "5Y", "Custom"]


@dataclass(frozen=True)
class Choices:
    page: str
    mode: str
    instrument: Instrument
    start: date
    end: date


def _navigation() -> str:
    """Page choice, mirrored in the address bar so a page can be bookmarked and survives a reload."""
    if "page" not in st.session_state:
        linked = {link: name for name, link in PAGE_LINKS.items()}.get(st.query_params.get("page"))
        st.session_state.page = linked or OVERVIEW
    with st.container(key="side_nav"):
        page = st.radio("Navigate", PAGES, key="page", label_visibility="collapsed", width="stretch", format_func=lambda name: f":material/{PAGE_ICONS[name]}: {name}")
    if st.query_params.get("page", PAGE_LINKS[OVERVIEW]) != PAGE_LINKS[page]:
        st.query_params["page"] = PAGE_LINKS[page]
    return page


def _title(text: str) -> None:
    st.html(f'<h2 class="q-side-title">{html.escape(text)}</h2>')


def _period() -> tuple[date, date]:
    st.session_state.setdefault("period", "1Y")
    period = st.segmented_control("Chart period", PERIODS, key="period", required=True, width="stretch")
    today = date.today()
    if period != "Custom":
        return md.date_range_for(period or "1Y", today)
    start = st.date_input("From", max_value=today, **state.keep("d_from", today - timedelta(days=365)))
    return start, st.date_input("To", max_value=today, **state.keep("d_to", today))


def render() -> tuple[Choices, st.delta_generator.DeltaGenerator]:
    """Draw the sidebar. Returns the choices and an empty slot that instrument_card fills once prices are loaded."""
    with st.sidebar:
        brand()
        page = _navigation()
        with st.container(key="side_data"):
            _title("Market data")
            mode = st.radio("Data mode", [ONLINE, DEMO], key="data_mode", horizontal=True, label_visibility="collapsed", width="stretch",
                            format_func=MODE_LABELS.get)
            slot = st.container()
            if st.button("Find an instrument", key="open_finder", icon=":material/search:", width="stretch", shortcut="Mod+K"):
                open_finder(mode)
            start, end = _period()
        with st.container(key="side_model"):
            _title("Model inputs")
            st.segmented_control("Option type", ["call", "put"], format_func=str.capitalize, required=True, width="stretch",
                                 **state.bind("option_type", "sb_type"))
            st.number_input("Risk-free rate (%)", min_value=-5.0, max_value=30.0, step=0.05, format="%.2f", **state.bind("rate", "sb_rate"))
            st.number_input("Dividend yield (%)", min_value=0.0, max_value=30.0, step=0.05, format="%.2f", **state.bind("div", "sb_div"))
        st.html('<p class="q-side-foot">Yahoo Finance prices are delayed or historical, never real-time. They are cached for 15 minutes.</p>')
    return Choices(page, mode, selected(mode), start, end), slot


def instrument_card(slot, market: MarketContext) -> None:
    """The selected instrument, with a one-word verdict on whether the model applies to it."""
    instrument = market.instrument
    if market.mode == DEMO:
        verdict, css = "Simulated", "sim"
    elif instrument.level == SUPPORTED and instrument.quote_type:
        verdict, css = "Model applies", "ok"
    elif instrument.level == ADJUST:
        verdict, css = "Model applies with an adjustment", "adjust"
    elif not instrument.quote_type:
        verdict, css = "Not loaded", "off"
    else:
        verdict, css = "Chart only", "off"
    meta = ", ".join(filter(None, (instrument.exchange, instrument.type_label if instrument.quote_type else "")))
    ticker = html.escape(instrument.symbol) if instrument.name != instrument.symbol else ""
    slot.html(f'<div class="q-instrument"><strong>{html.escape(instrument.name)}</strong><span class="q-ticker">{ticker}</span>'
              f'<span class="q-instrument-meta">{html.escape(meta)}</span><span class="q-verdict {css}">{verdict}</span></div>')
