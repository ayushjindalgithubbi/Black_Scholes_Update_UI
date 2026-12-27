"""Streamlit caching around the data layer.

  prices and option chains   15 minutes
  instrument searches        1 hour (names and tickers rarely change)

Exceptions are never cached here. components/context.py keeps a short memory of failures instead, so that moving a
slider while Yahoo is unreachable does not trigger a new request each time."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
import streamlit as st

from modules import market_data as md
from modules.demo_data import demo_history
from modules.instrument_search import SearchResult, search_instruments
from modules.option_chain import get_chain, implied_smile

CACHE_TTL = 900
SEARCH_TTL = 3600


@dataclass(frozen=True)
class PriceData:
    history: pd.DataFrame
    meta: dict
    retrieved_at: str        # when Yahoo answered, not when the cached copy was read


@st.cache_data(ttl=CACHE_TTL, max_entries=64, show_spinner=False)
def load_prices(ticker: str, start: date, end: date) -> PriceData:
    history, meta = md.fetch_history_with_meta(ticker, start, end)
    return PriceData(history, meta, md.utc_now())


@st.cache_data(max_entries=16, show_spinner=False)
def load_demo_prices(symbol: str, start: date, end: date) -> pd.DataFrame:
    return demo_history(symbol, start, end)


@st.cache_data(ttl=CACHE_TTL, max_entries=64, show_spinner=False)
def load_expiries(ticker: str) -> list[str]:
    """Listed expiries, or [] when Yahoo lists none. That answer is cached too: most NSE symbols have no options on
    Yahoo, and asking again on every input change would be a wasted request."""
    try:
        return md.list_expiries(ticker)
    except md.MarketDataError as exc:
        if exc.kind == "no_options":
            return []
        raise


@st.cache_data(ttl=CACHE_TTL, max_entries=64, show_spinner=False)
def load_chain(ticker: str, expiry: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return get_chain(ticker, expiry)


@st.cache_data(ttl=CACHE_TTL, max_entries=64, show_spinner=False)
def load_smile(ticker: str, expiry: str, spot: float, T: float, r: float, q: float) -> pd.DataFrame:
    """Implied volatility by strike. Solving a full chain takes about a tenth of a second, so the answer is kept for as
    long as the price, rate and dividend stay the same."""
    calls, puts = load_chain(ticker, expiry)
    return implied_smile(calls, puts, spot, T, r, q)


@st.cache_data(ttl=SEARCH_TTL, max_entries=512, show_spinner=False)
def find_instruments(query: str, type_filter: str | None, market: str | None, broad: bool) -> SearchResult:
    return search_instruments(query, type_filter, market, broad)
