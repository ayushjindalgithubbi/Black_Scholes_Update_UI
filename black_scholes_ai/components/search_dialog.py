"""The instrument finder: a dialog that searches Yahoo Finance while you type.

The search field waits for a 350 ms pause before it sends anything, results are cached for an hour, and the dialog
reruns on its own, so typing never reloads the dashboards behind it."""
from __future__ import annotations

import html
import re

import streamlit as st

from components import data_cache
from components.context import DEMO
from modules import market_data as md
from modules.demo_data import DEMO_INSTRUMENTS
from modules.instrument_search import (COOLDOWN, DEFAULT_INSTRUMENT, MARKET_FILTERS, MIN_QUERY_LENGTH, STARTERS, TYPE_FILTERS,
                                       SearchResult, as_symbol, clean_query, match_starters)
from modules.instruments import ADJUST, BLOCKED, VIEW_ONLY, Instrument

FIRST_PAGE, MORE_ROWS, RECENT_LIMIT = 8, 12, 5
URL_KEY = "symbol"
_MARKDOWN = re.compile(r"([\\`*_{}\[\]()<>#+\-.!|~$:])")


# --- Selection ---------------------------------------------------------------------------------------

def selected(mode: str) -> Instrument:
    """The instrument chosen for this data mode. Online and demo keep separate choices."""
    if mode == DEMO:
        return st.session_state.setdefault("demo_instrument", DEMO_INSTRUMENTS[0])
    if "instrument" not in st.session_state:
        symbol = as_symbol(st.query_params.get(URL_KEY))      # a bookmarked or reloaded page
        st.session_state.instrument = Instrument(symbol, symbol) if symbol else DEFAULT_INSTRUMENT
    return st.session_state.instrument


def choose(instrument: Instrument, mode: str) -> None:
    if mode == DEMO:
        st.session_state.demo_instrument = instrument
        return
    st.session_state.instrument = instrument
    st.query_params[URL_KEY] = instrument.symbol
    recent = [i for i in st.session_state.get("recent_instruments", []) if i.symbol != instrument.symbol]
    st.session_state.recent_instruments = [instrument, *recent][:RECENT_LIMIT]


# --- Rows ---------------------------------------------------------------------------------------------

def _escape(text: str) -> str:
    """Names come from Yahoo, so nothing in them may act as Markdown."""
    return _MARKDOWN.sub(r"\\\1", text)


def _head() -> None:
    st.html('<div class="q-row q-row-head" aria-hidden="true"><span>Company or name</span><span>Ticker</span>'
            "<span>Exchange</span><span>Type</span></div>")


def _row(instrument: Instrument, mode: str, group: str) -> None:
    current = instrument.symbol == selected(mode).symbol
    suffix = " (chart only)" if instrument.level == VIEW_ONLY else ""
    label = (f"**{_escape(instrument.name)}** :blue[{_escape(instrument.symbol)}] :gray[{_escape(instrument.venue or 'Not stated')}] "
             f":violet[{_escape(instrument.type_label + suffix)}]")
    with st.container(key=f"row_{'on' if current else 'off'}_{group}_{instrument.symbol}"):
        if st.button(label, key=f"pick_{group}_{instrument.symbol}", type="tertiary", width="stretch", disabled=instrument.level == BLOCKED,
                     on_click=choose, args=(instrument, mode)):
            st.rerun()
        if instrument.level in (BLOCKED, VIEW_ONLY, ADJUST):
            st.html(f'<p class="q-row-note {instrument.level}">{html.escape(instrument.note)}</p>')


def _rows(instruments: list[Instrument], mode: str, group: str) -> None:
    with st.container(key=f"list_{group}", gap=None):
        _head()
        for instrument in instruments:
            _row(instrument, mode, group)


def _heading(text: str) -> None:
    st.html(f'<h3 class="q-find-head">{html.escape(text)}</h3>')


# --- States -------------------------------------------------------------------------------------------

def _before_typing(mode: str) -> None:
    recent = st.session_state.get("recent_instruments", [])
    if recent:
        _heading("Recent")
        _rows(recent, mode, "recent")
    _heading("Popular starting points")
    _rows([i for i in STARTERS if i.symbol not in {r.symbol for r in recent}][:FIRST_PAGE], mode, "starter")


def _failed(error: md.MarketDataError, query: str, mode: str) -> None:
    wait = COOLDOWN.remaining()
    text = (f"Yahoo Finance is limiting requests, so search is paused for {wait} seconds." if error.kind == "rate_limited" and wait
            else f"Search is unavailable right now. {md.hint(error.kind)}")
    st.warning(text, icon=":material/cloud_off:")
    if st.button("Try again", key="search_retry", icon=":material/refresh:"):
        st.session_state.pop("search_failure", None)
        st.rerun(scope="fragment")
    _exact(query, mode)
    matches = match_starters(query)
    _heading("Matches in the built-in starter list" if matches else "Built-in starter list")
    _rows(matches or list(STARTERS), mode, "fallback")


def _exact(query: str, mode: str) -> None:
    """Load a symbol exactly as typed. Prices are fetched next, so a wrong symbol is reported there."""
    symbol = as_symbol(query)
    if symbol and st.button(f"Load \u201c{_escape(symbol)}\u201d as an exact Yahoo symbol", key="search_exact", icon=":material/keyboard:",
                            on_click=choose, args=(Instrument(symbol, symbol), mode)):
        st.rerun()


def _nothing_found(query: str, mode: str, filtered: bool) -> None:
    advice = "Clear the filters, check the spelling, or try the ticker." if filtered else "Check the spelling, or try the ticker."
    st.html(f'<div class="q-none"><strong>No match for \u201c{html.escape(query)}\u201d</strong><p>{advice} Indian shares end in .NS (NSE) or '
            ".BO (BSE), and index symbols start with ^.</p></div>")
    _exact(query, mode)


def _found(result: SearchResult, mode: str, shown: int, can_widen: bool) -> None:
    if result.approximate:
        st.html(f'<div class="q-note caution" role="note">Nothing matches \u201c{html.escape(result.query)}\u201d exactly. These are the closest names '
                "Yahoo suggests, so check the company before you pick one.</div>")
    _rows(list(result.instruments[:shown]), mode, "hit")
    hidden = len(result.instruments) - shown
    if hidden > 0 or can_widen:
        label = f"Show more ({hidden} left)" if hidden > 0 else "Look for more matches"
        if st.button(label, key="search_more", icon=":material/expand_more:"):
            st.session_state.search_shown = shown + MORE_ROWS
            st.rerun(scope="fragment")


def _search(query: str, type_filter: str | None, market: str | None, broad: bool) -> SearchResult:
    """One search. A failed query is remembered until it changes or the user retries, so reruns do not repeat it."""
    request = (query, type_filter, market, broad)
    remembered = st.session_state.get("search_failure")
    if remembered and remembered[0] == request and (remembered[1].kind != "rate_limited" or COOLDOWN.remaining()):
        raise remembered[1]
    try:
        result = data_cache.find_instruments(*request)
    except md.MarketDataError as exc:
        st.session_state.search_failure = (request, exc)
        raise
    st.session_state.pop("search_failure", None)
    return result


# --- Dialog --------------------------------------------------------------------------------------------

def open_finder(mode: str) -> None:
    """Start from an empty search each time the dialog opens."""
    for key in ("search_query", "search_type", "search_market", "search_shown", "search_failure", "search_last"):
        st.session_state.pop(key, None)
    _finder(mode)


@st.dialog("Find an instrument", width="large")
def _finder(mode: str) -> None:
    if mode == DEMO:
        st.html('<p class="q-find-note">Offline demo mode has three simulated instruments and makes no requests. Switch to Yahoo Finance to '
                "search real companies.</p>")
        _rows(list(DEMO_INSTRUMENTS), mode, "demo")
        return

    raw = st.text_input("Company name or ticker", key="search_query", type="search", live="350ms",
                        placeholder="Try Infosys, TSLA, Nifty or gold", label_visibility="collapsed")
    with st.container(key="search_filters", horizontal=True, gap="medium"):
        type_filter = st.pills("Type", list(TYPE_FILTERS), key="search_type", label_visibility="collapsed", wrap=True)
        market = st.pills("Market", list(MARKET_FILTERS), key="search_market", label_visibility="collapsed", wrap=True)

    query = clean_query(raw)
    if (query, type_filter, market) != st.session_state.get("search_last"):       # new search: back to the first page
        st.session_state.search_last, st.session_state.search_shown = (query, type_filter, market), FIRST_PAGE
    shown = st.session_state.search_shown

    if not query:
        _before_typing(mode)
    elif len(query) < MIN_QUERY_LENGTH:
        st.html('<p class="q-find-note">Keep typing to search, or load a one-letter ticker directly.</p>')
        _exact(query, mode)
    else:
        broad = shown > FIRST_PAGE
        with st.skeleton(height=300):
            try:
                result = _search(query, type_filter, market, broad)
            except md.MarketDataError as exc:
                _failed(exc, query, mode)
            else:
                if result.instruments:
                    _found(result, mode, shown, can_widen=not result.broad)
                else:
                    _nothing_found(query, mode, filtered=bool(type_filter or market))
    st.html('<p class="q-find-note">Results come from Yahoo Finance and cover what Yahoo lists, which is broad but not every instrument in the '
            "world. A listed company does not always have listed options.</p>")
