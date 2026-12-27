"""Find any instrument Yahoo Finance covers, by company name or ticker.

Two Yahoo endpoints are used through yfinance:

  yf.Search   relevance-ranked, tolerant of partial names, but returns at most about seven matches
  yf.Lookup   up to 100 matches and can be limited to one instrument type

A plain query goes to Search. Asking for more matches, or picking a type or market, also goes to Lookup. If Search finds
nothing, one fuzzy query runs to catch typos, and its results are flagged as approximate.

Coverage is whatever Yahoo returns. Yahoo offers no guaranteed or exhaustive API, so nothing here claims completeness.
Errors surface as MarketDataError with a `kind`, like the rest of the data layer. This module never invents a result.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable

import yfinance as yf

from .instruments import BLOCKED, INDIA, US, Instrument, from_yahoo
from .market_data import NON_TRANSIENT_KINDS, STOCK_UNIVERSE, MarketDataError, call_with_retries, normalise_ticker

MIN_QUERY_LENGTH = 2
MAX_QUERY_LENGTH = 60
SEARCH_TIMEOUT = 6           # seconds; shorter than price requests because someone is waiting on each keystroke
SEARCH_ATTEMPTS = 2
SEARCH_COUNT = 12
LOOKUP_COUNT = 100
COOLDOWN_SECONDS = 60        # pause after Yahoo answers "too many requests"

# Filter label -> (Yahoo type, yf.Lookup method)
TYPE_FILTERS: dict[str, tuple[str, str]] = {
    "Stocks": ("EQUITY", "get_stock"),
    "ETFs": ("ETF", "get_etf"),
    "Indices": ("INDEX", "get_index"),
    "Currencies": ("CURRENCY", "get_currency"),
    "Crypto": ("CRYPTOCURRENCY", "get_cryptocurrency"),
    "Futures": ("FUTURE", "get_future"),
}
MARKET_FILTERS: dict[str, str] = {"India": INDIA, "United States": US}


@dataclass(frozen=True)
class SearchResult:
    query: str
    instruments: tuple[Instrument, ...]
    approximate: bool = False    # True when only the fuzzy query matched
    broad: bool = False          # True when Lookup was consulted as well


class Cooldown:
    """Shared pause after a rate limit. Yahoo limits by IP address, so every session in this process must wait."""

    def __init__(self, seconds: float = COOLDOWN_SECONDS, clock: Callable[[], float] = time.monotonic):
        self._seconds, self._clock = seconds, clock
        self._until = 0.0
        self._lock = threading.Lock()

    def trip(self) -> None:
        with self._lock:
            self._until = self._clock() + self._seconds

    def remaining(self) -> int:
        with self._lock:
            return max(0, int(self._until - self._clock() + 0.999))

    def reset(self) -> None:
        with self._lock:
            self._until = 0.0


COOLDOWN = Cooldown()


def clean_query(raw: str | None) -> str:
    """Collapse whitespace, drop control characters and cap the length."""
    text = "".join(ch if ch.isprintable() else " " for ch in (raw or ""))
    return " ".join(text.split())[:MAX_QUERY_LENGTH]


def as_symbol(raw: str | None) -> str | None:
    """The query as an exact Yahoo symbol, or None when it cannot be one."""
    try:
        return normalise_ticker(clean_query(raw))
    except MarketDataError:
        return None


def _request(fn: Callable, what: str):
    """One guarded Yahoo call: skipped during a cooldown, retried once for network trouble, never after a rate limit."""
    wait = COOLDOWN.remaining()
    if wait:
        raise MarketDataError(f"Yahoo Finance is limiting requests. Search resumes in {wait} seconds", kind="rate_limited")
    try:
        return call_with_retries(fn, what, attempts=SEARCH_ATTEMPTS, no_retry=NON_TRANSIENT_KINDS + ("rate_limited",))
    except MarketDataError as exc:
        if exc.kind == "rate_limited":
            COOLDOWN.trip()
        raise


def _search(query: str, fuzzy: bool = False) -> list[Instrument]:
    def call():
        return yf.Search(query, max_results=SEARCH_COUNT, news_count=0, lists_count=0, include_cb=False, recommended=0,
                         enable_fuzzy_query=fuzzy, timeout=SEARCH_TIMEOUT, raise_errors=True).quotes

    return _parse(_request(call, f"instruments matching '{query}'"))


def _lookup(query: str, type_filter: str | None) -> list[Instrument]:
    method = TYPE_FILTERS[type_filter][1] if type_filter else "get_all"

    def call():
        return getattr(yf.Lookup(query, timeout=SEARCH_TIMEOUT, raise_errors=True), method)(count=LOOKUP_COUNT)

    frame = _request(call, f"instruments matching '{query}'")
    if frame is None or frame.empty:
        return []
    frame = frame.astype(object).where(frame.notna(), None)
    return _parse(dict(row, symbol=symbol) for symbol, row in frame.to_dict("index").items())


def _parse(rows: Iterable[dict]) -> list[Instrument]:
    found: dict[str, Instrument] = {}
    for row in rows or ():
        instrument = from_yahoo(row) if isinstance(row, dict) else None
        if instrument is not None:
            found.setdefault(instrument.symbol, instrument)
    return list(found.values())


def rank(instruments: Iterable[Instrument], query: str) -> list[Instrument]:
    """Yahoo's order, except that an exact ticker match comes first and unselectable rows come last."""
    wanted = query.upper()

    def key(instrument: Instrument) -> tuple[int, int]:
        symbol = instrument.symbol.upper()
        exact = 0 if symbol == wanted else 1 if symbol.split(".")[0] == wanted else 2
        return (1 if instrument.level == BLOCKED else 0, exact)

    return sorted(instruments, key=key)   # sorted() is stable, so Yahoo's relevance order survives within each group


def search_instruments(query: str, type_filter: str | None = None, market: str | None = None,
                       broad: bool = False) -> SearchResult:
    """Search Yahoo Finance. Raises MarketDataError when Yahoo cannot be reached or limits requests."""
    query = clean_query(query)
    if len(query) < MIN_QUERY_LENGTH:
        return SearchResult(query, ())
    if type_filter is not None and type_filter not in TYPE_FILTERS:
        raise ValueError(f"Unknown instrument type filter: {type_filter!r}")
    if market is not None and market not in MARKET_FILTERS:
        raise ValueError(f"Unknown market filter: {market!r}")

    broad = broad or type_filter is not None or market is not None
    found = _search(query)
    if broad:
        known = {instrument.symbol for instrument in found}
        found += [i for i in _lookup(query, type_filter) if i.symbol not in known]
    approximate = False
    if not found:
        found, approximate = _search(query, fuzzy=True), True
    if type_filter is not None:
        found = [i for i in found if i.quote_type == TYPE_FILTERS[type_filter][0]]
    if market is not None:
        found = [i for i in found if i.country == MARKET_FILTERS[market]]
    return SearchResult(query, tuple(rank(found, query)), approximate and bool(found), broad)


# --- Starter list: shown before typing, and the fallback when Yahoo cannot be searched ----------------

def _starter(name: str, symbol: str) -> Instrument:
    if symbol.endswith(".NS"):
        venue = ("NSE", INDIA)
    else:
        venue = {"^NSEI": ("NSE", INDIA), "^BSESN": ("BSE", INDIA), "^GSPC": ("S&P", US)}.get(symbol, ("NASDAQ", US))
    return Instrument(symbol, name, "INDEX" if symbol.startswith("^") else "EQUITY", *venue)


STARTERS: tuple[Instrument, ...] = tuple(_starter(name, symbol) for name, symbol in STOCK_UNIVERSE.items())
DEFAULT_INSTRUMENT = STARTERS[0]


def match_starters(query: str) -> list[Instrument]:
    """Starter entries containing every word of the query in their name or symbol. No network involved."""
    words = clean_query(query).lower().split()
    return [i for i in STARTERS if all(w in f"{i.name} {i.symbol}".lower() for w in words)]
