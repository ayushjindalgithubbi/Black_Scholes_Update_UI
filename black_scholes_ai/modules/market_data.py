"""Yahoo Finance access via yfinance.

Rules enforced here:
- Only data the provider returns is used. Nothing is generated or filled in.
- Every request has a timeout. Transient failures (network, timeout, rate limit) are retried a bounded number
  of times. Bad input and empty responses are not retried.
- Errors carry a `kind` so the UI can say what went wrong and what to do next.
- Yahoo daily bars are always labelled delayed or historical, never live.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests
import yfinance as yf

# Starter list: shown before anything is typed and used as the fallback when Yahoo search is unavailable. It does not
# limit what can be selected. The full search lives in modules/instrument_search.py.
STOCK_UNIVERSE = {
    "Nifty 50 Index": "^NSEI",
    "Sensex": "^BSESN",
    "Reliance Industries": "RELIANCE.NS",
    "Tata Consultancy Services": "TCS.NS",
    "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "State Bank of India": "SBIN.NS",
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "S&P 500 Index": "^GSPC",
}

PERIOD_DAYS = {"1M": 31, "3M": 92, "6M": 183, "1Y": 366, "2Y": 731, "5Y": 1827}
REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume")
REQUEST_TIMEOUT = 10          # seconds per request
MAX_ATTEMPTS = 3              # total attempts for transient errors
RETRY_DELAYS = (0.5, 1.5)     # seconds slept between attempts
FRESH_BAR_MAX_AGE_DAYS = 4    # a last bar older than this is reported as historical
NON_TRANSIENT_KINDS = ("unknown", "invalid_ticker")

# Let yfinance raise real network errors instead of hiding them behind an empty DataFrame, so they can be
# classified and retried. yfinance 1.x replaced the per-call raise_errors flag with this global setting.
try:
    yf.config.debug.hide_exceptions = False
except AttributeError:  # older yfinance without the config object
    pass

USER_HINTS = {
    "invalid_ticker": "Check the symbol. NSE stocks need the .NS suffix (RELIANCE.NS); indices start with ^ (^NSEI).",
    "invalid_range": "The end date must be after the start date.",
    "empty": "Yahoo returned no price rows. Try a longer period or check the symbol.",
    "network": "Yahoo Finance could not be reached. Check your internet connection and try again shortly.",
    "timeout": "Yahoo Finance did not respond in time. Try again shortly.",
    "rate_limited": "Yahoo Finance is rate-limiting requests. Wait a minute before retrying; results are cached for 15 minutes.",
    "no_options": "Yahoo Finance has no listed option data for this symbol. Enter the premium manually.",
    "refused": "Yahoo Finance did not accept the request, usually because too many came from this network. Try again in a few minutes.",
    "unknown": "An unexpected data error occurred.",
}


class MarketDataError(RuntimeError):
    def __init__(self, message: str, kind: str = "unknown"):
        super().__init__(message)
        self.kind = kind


def hint(kind: str) -> str:
    return USER_HINTS.get(kind, USER_HINTS["unknown"])


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


@dataclass(frozen=True)
class DataStatus:
    mode: str            # "online" or "demo"
    freshness: str       # "latest" | "historical" | "simulated"
    source: str
    last_bar: str | None
    retrieved_at: str

    def badge(self) -> tuple[str, str]:
        """(text, css class). Simulated data is always labelled as such."""
        if self.mode == "demo":
            return "SIMULATED DEMO DATA · NOT MARKET PRICES", "sim"
        if self.freshness == "latest":
            return "LATEST AVAILABLE DAILY BAR · DELAYED, NOT REAL-TIME", "delayed"
        return "HISTORICAL DAILY BARS · DELAYED, NOT REAL-TIME", "delayed"


@dataclass
class Snapshot:
    ticker: str
    name: str
    currency: str
    latest_price: float | None
    prev_close: float | None
    change: float | None
    change_pct: float | None
    avg_volume: float | None
    last_bar: str | None
    source: str = "Yahoo Finance (via yfinance)"
    fetched_at: str = ""


def classify_freshness(last_bar: date, today: date | None = None) -> str:
    today = today or date.today()
    return "latest" if (today - last_bar).days <= FRESH_BAR_MAX_AGE_DAYS else "historical"


def _classify(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".lower()
    if "delisted" in text or "no timezone found" in text or "invalid symbol" in text:
        return "invalid_ticker"
    if "429" in text or "too many requests" in text or "rate limit" in text or "rate-limit" in text:
        return "rate_limited"
    if isinstance(exc, (TimeoutError, requests.Timeout)) or "timed out" in text or "timeout" in text:
        return "timeout"
    if (isinstance(exc, (ConnectionError, requests.ConnectionError)) or "could not resolve" in text
            or "name resolution" in text or "connection" in text or "curl" in text or "failed to perform" in text
            or "currently down" in text):
        return "network"
    return "unknown"


def call_with_retries(fn, what: str, attempts: int = MAX_ATTEMPTS, no_retry: tuple[str, ...] = NON_TRANSIENT_KINDS):
    """Run fn with bounded retries for transient errors. Raises MarketDataError with a kind.
    Kinds listed in no_retry fail on the first attempt."""
    kind, last = "unknown", None
    for attempt in range(attempts):
        try:
            return fn()
        except MarketDataError:
            raise
        except Exception as exc:
            last, kind = exc, _classify(exc)
            if kind in no_retry or attempt == attempts - 1:
                break
            time.sleep(RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)])
    raise MarketDataError(f"Request for {what} failed ({kind.replace('_', ' ')}): {last}", kind=kind)


def normalise_ticker(raw: str) -> str:
    t = (raw or "").strip().upper()
    if not t or len(t) > 24 or any(ch in t for ch in " ,;/\\\t"):
        raise MarketDataError("Invalid ticker symbol", kind="invalid_ticker")
    return t


def date_range_for(period_key: str, today: date | None = None) -> tuple[date, date]:
    today = today or date.today()
    if period_key not in PERIOD_DAYS:
        raise MarketDataError(f"Unknown period {period_key!r}", kind="invalid_range")
    return today - timedelta(days=PERIOD_DAYS[period_key]), today + timedelta(days=1)


def fetch_history(ticker: str, start: date, end: date, timeout: float = REQUEST_TIMEOUT) -> pd.DataFrame:
    """Daily OHLCV indexed by date. Raises MarketDataError with kind on any failure."""
    return fetch_history_with_meta(ticker, start, end, timeout)[0]


def fetch_history_with_meta(ticker: str, start: date, end: date,
                            timeout: float = REQUEST_TIMEOUT) -> tuple[pd.DataFrame, dict]:
    """fetch_history plus the instrument details Yahoo sends in the same response (name, currency, type, exchange).

    This costs no extra request. The details are optional, so they come back as {} if the provider omits them."""
    ticker = normalise_ticker(ticker)
    if end <= start:
        raise MarketDataError("End date must be after start date", kind="invalid_range")

    def _request():
        source = yf.Ticker(ticker)
        frame = source.history(start=start.isoformat(), end=end.isoformat(), auto_adjust=False, timeout=timeout)
        return frame, _chart_metadata(source)

    df, meta = call_with_retries(_request, f"{ticker} price history")
    if df is None or df.empty or not set(REQUIRED_COLUMNS) <= set(df.columns):
        raise MarketDataError(f"No price history returned for {ticker} between {start} and {end}", kind="empty")
    df = df[list(REQUIRED_COLUMNS)].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    df = df.dropna(subset=["Close"])
    if df.empty:
        raise MarketDataError(f"Yahoo returned only empty rows for {ticker}", kind="empty")
    return df, meta


META_KEYS = ("currency", "instrumentType", "exchangeName", "fullExchangeName", "longName", "shortName")


def _chart_metadata(source) -> dict:
    try:
        meta = source.history_metadata or {}
        return {key: meta.get(key) for key in META_KEYS if meta.get(key)}
    except Exception:
        return {}  # optional details; prices still display


def fetch_snapshot(ticker: str, history: pd.DataFrame, fetch_meta: bool = False,
                   name: str | None = None, currency: str = "") -> Snapshot:
    """Price statistics from history already fetched. Pass name and currency when they are known (see
    fetch_history_with_meta). fetch_meta looks them up instead, at the cost of one extra call."""
    ticker = normalise_ticker(ticker)
    name = name or ticker
    if fetch_meta:
        try:
            info = yf.Ticker(ticker).info or {}
            name = info.get("shortName") or info.get("longName") or ticker
            currency = info.get("currency") or ""
        except Exception:
            pass  # optional metadata; prices still display
    close = history["Close"]
    latest = float(close.iloc[-1]) if len(close) else None
    prev = float(close.iloc[-2]) if len(close) > 1 else None
    change = latest - prev if latest is not None and prev is not None else None
    change_pct = (change / prev * 100) if change is not None and prev else None
    avg_vol = float(history["Volume"].tail(30).mean()) if history["Volume"].sum() > 0 else None
    return Snapshot(
        ticker=ticker, name=name, currency=currency,
        latest_price=latest, prev_close=prev, change=change, change_pct=change_pct,
        avg_volume=avg_vol,
        last_bar=history.index[-1].strftime("%d %b %Y"),
        fetched_at=utc_now(),
    )


def empty_snapshot(ticker: str) -> Snapshot:
    """Placeholder when no market data is loaded. Prices stay None so nothing is passed off as a quote."""
    return Snapshot(ticker=ticker or "", name=ticker or "Manual input", currency="", latest_price=None,
                    prev_close=None, change=None, change_pct=None, avg_volume=None, last_bar=None, fetched_at="")


def check_options_answer(source, ticker: str) -> None:
    """Raise when Yahoo turned an options request down.

    Yahoo guards its options data with a token and refuses requests without one. yfinance reports that as an empty
    list, which looks exactly like "this symbol has no options". A real answer always includes a quote of the
    underlying, so a missing quote tells the two apart."""
    if getattr(source, "_underlying", None) == {}:
        raise MarketDataError(f"Yahoo Finance did not accept the options request for {ticker}", kind="refused")


def list_expiries(ticker: str) -> list[str]:
    """Listed option expiries. Raises MarketDataError(kind='no_options') when Yahoo has none (common for NSE)."""
    ticker = normalise_ticker(ticker)

    def _request():
        source = yf.Ticker(ticker)
        expiries = list(source.options or [])
        if not expiries:
            check_options_answer(source, ticker)
        return expiries

    expiries = call_with_retries(_request, f"{ticker} option expiries")
    if not expiries:
        raise MarketDataError(f"No listed option expiries for {ticker}", kind="no_options")
    return expiries


def expiry_dates(ticker: str) -> list[str]:
    """Convenience wrapper that never raises. Returns [] when unavailable."""
    try:
        return list_expiries(ticker)
    except MarketDataError:
        return []
