"""The market data one run of the app works with, loaded once and shared by every dashboard."""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable, TypeVar

import pandas as pd
import streamlit as st

from components import data_cache
from modules import market_data as md
from modules.instruments import Instrument, PriceCheck, check_prices, with_metadata

T = TypeVar("T")

ONLINE = "Online · Yahoo Finance"
DEMO = "Offline demo · simulated data"

# Prices are loaded further back than the visible period, so moving averages and 252-day volatility are complete from
# the first visible day. Periods up to two years share one request, so switching between them costs nothing.
WARM_UP_DAYS = 400
SHARED_LOOKBACK_DAYS = 1200
DEMO_LOOKBACK_DAYS = 2300        # one fixed path for all periods, so the simulated "latest price" does not jump
FAILURE_MEMORY_SECONDS = 45


@dataclass(frozen=True)
class MarketContext:
    mode: str
    instrument: Instrument
    history: pd.DataFrame | None          # the visible period
    full_history: pd.DataFrame | None     # the visible period plus warm-up
    snapshot: md.Snapshot
    status: md.DataStatus | None
    error: md.MarketDataError | None
    price_check: PriceCheck
    last_success: str | None = None

    @property
    def online(self) -> bool:
        return self.mode == ONLINE

    @property
    def has_prices(self) -> bool:
        return self.history is not None and not self.history.empty

    @property
    def model_price(self) -> float | None:
        """The latest close, but only when it is a valid underlying for the model."""
        if self.has_prices and self.instrument.priceable and self.price_check.usable:
            return self.snapshot.latest_price
        return None

    @property
    def source_note(self) -> str:
        """Provenance for exports and chart captions."""
        if self.mode == DEMO:
            return "Simulated data, not market prices"
        return "Yahoo Finance daily bars, delayed"

    @property
    def file_stem(self) -> str:
        symbol = "".join(ch if ch.isalnum() else "_" for ch in self.instrument.symbol).strip("_").lower()
        return f"simulated_{symbol}" if self.mode == DEMO else symbol

    @property
    def currency(self) -> str:
        return self.snapshot.currency


def load(mode: str, instrument: Instrument, start: date, end: date) -> MarketContext:
    return _load_online(instrument, start, end) if mode == ONLINE else _load_demo(instrument, start, end)


def _visible(full: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    return full.loc[(full.index >= pd.Timestamp(start)) & (full.index <= pd.Timestamp(end))]


def _load_demo(instrument: Instrument, start: date, end: date) -> MarketContext:
    fetch_start = min(start - timedelta(days=WARM_UP_DAYS), date.today() - timedelta(days=DEMO_LOOKBACK_DAYS))
    full = data_cache.load_demo_prices(instrument.symbol, fetch_start, date.today())
    history = _visible(full, start, end)
    if history.empty:
        history = full.tail(2)
    snapshot = md.fetch_snapshot(instrument.symbol, history, name=instrument.name)
    snapshot.source = "Simulated (offline demo)"
    status = md.DataStatus(mode="demo", freshness="simulated", source=snapshot.source, last_bar=snapshot.last_bar,
                           retrieved_at=md.utc_now())
    return MarketContext(DEMO, instrument, history, full, snapshot, status, None, check_prices(full))


def _load_online(instrument: Instrument, start: date, end: date) -> MarketContext:
    successes: dict = st.session_state.setdefault("last_success", {})
    fetch_start = min(start - timedelta(days=WARM_UP_DAYS), date.today() - timedelta(days=SHARED_LOOKBACK_DAYS))
    fetch_end = max(end, date.today()) + timedelta(days=1)
    try:
        if end <= start:
            raise md.MarketDataError("End date must be after start date", kind="invalid_range")
        prices = _fetch(instrument.symbol, fetch_start, fetch_end)
        history = _visible(prices.history, start, end)
        if history.empty:
            raise md.MarketDataError(f"No price history returned for {instrument.symbol} between {start} and {end}", kind="empty")
    except md.MarketDataError as exc:
        return MarketContext(ONLINE, instrument, None, None, md.empty_snapshot(instrument.symbol), None, exc,
                             check_prices(None), successes.get(instrument.symbol))
    instrument = with_metadata(instrument, prices.meta)
    snapshot = md.fetch_snapshot(instrument.symbol, history, name=instrument.name, currency=instrument.currency)
    successes[instrument.symbol] = prices.retrieved_at
    status = md.DataStatus(mode="online", freshness=md.classify_freshness(history.index[-1].date()), source=snapshot.source,
                           last_bar=snapshot.last_bar, retrieved_at=prices.retrieved_at)
    return MarketContext(ONLINE, instrument, history, prices.history, snapshot, status, None, check_prices(prices.history),
                         prices.retrieved_at)


def _fetch(symbol: str, start: date, end: date) -> data_cache.PriceData:
    return once(("prices", symbol, start, end), lambda: data_cache.load_prices(symbol, start, end))


def once(key: tuple, load: Callable[[], T]) -> T:
    """Run a cached loader, but remember a failure for a short while. Streamlit does not cache exceptions, so without
    this every unrelated click would repeat a request that has just failed."""
    failures: dict = st.session_state.setdefault("recent_failures", {})
    remembered = failures.get(key)
    if remembered and time.monotonic() - remembered[1] < FAILURE_MEMORY_SECONDS:
        raise remembered[0]
    try:
        value = load()
    except md.MarketDataError as exc:
        failures[key] = (exc, time.monotonic())
        raise
    failures.pop(key, None)
    return value


def forget_failures() -> None:
    """Let the next run ask Yahoo again straight away. Used by the Retry button."""
    st.session_state["recent_failures"] = {}
