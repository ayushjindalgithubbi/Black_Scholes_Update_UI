"""A small in-memory stand-in for Yahoo Finance, so search and dashboard tests run offline and repeat exactly.

It copies the shapes yfinance 1.x really returns (checked against live responses): Search rows with `shortname`,
`quoteType` and `exchange`, Lookup frames indexed by symbol with lower-case types, chart metadata, and option chains.
Every request is recorded in `requests`, and `fail` makes the next requests raise.
"""
from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yfinance as yf

from modules import black_scholes as bs

# symbol: (long name, type, exchange code, display name, currency, last close, annual volatility)
LISTINGS = {
    "^NSEI": ("NIFTY 50", "INDEX", "NSI", "NSE", "INR", 25000.0, 0.14),
    "^BSESN": ("S&P BSE SENSEX", "INDEX", "BSE", "BSE", "INR", 82000.0, 0.14),
    "^INDIAVIX": ("INDIA VIX", "INDEX", "NSI", "NSE", "INR", 13.2, 0.9),
    "INFY.NS": ("Infosys Limited", "EQUITY", "NSI", "NSE", "INR", 1500.0, 0.25),
    "INFY": ("Infosys Limited", "EQUITY", "NYQ", "NYSE", "USD", 17.5, 0.28),
    "TATAMOTORS.NS": ("Tata Motors Limited", "EQUITY", "NSI", "NSE", "INR", 700.0, 0.33),
    "M&M.NS": ("Mahindra & Mahindra Limited", "EQUITY", "NSI", "NSE", "INR", 3100.0, 0.27),
    "AAPL": ("Apple Inc.", "EQUITY", "NMS", "NASDAQ", "USD", 250.0, 0.26),
    "TSLA": ("Tesla, Inc.", "EQUITY", "NMS", "NASDAQ", "USD", 400.0, 0.55),
    "SPY": ("SPDR S&P 500 ETF Trust", "ETF", "PCX", "NYSEArca", "USD", 600.0, 0.15),
    "7203.T": ("Toyota Motor Corporation", "EQUITY", "JPX", "Tokyo", "JPY", 2900.0, 0.22),
    "BTC-USD": ("Bitcoin USD", "CRYPTOCURRENCY", "CCC", "CCC", "USD", 90000.0, 0.5),
    "EURUSD=X": ("EUR/USD", "CURRENCY", "CCY", "CCY", "USD", 1.0834, 0.07),
    "GC=F": ("Gold Feb 27", "FUTURE", "CMX", "COMEX", "USD", 2650.0, 0.15),
    "VFIAX": ("Vanguard 500 Index Fund Admiral Shares", "MUTUALFUND", "NAS", "NASDAQ", "USD", 550.0, 0.15),
    "AAPL270115C00250000": ("AAPL Jan 2027 250.000 call", "OPTION", "OPR", "OPR", "USD", 12.0, 0.9),
}
RATE = 0.045                 # the rate behind the fake AAPL and SPY option prices
OPTIONABLE = ("AAPL", "SPY")


def history(symbol: str, start: date, end: date) -> pd.DataFrame:
    """A deterministic price path that ends exactly at the listing's last close."""
    _, kind, _, _, _, last, vol = LISTINGS[symbol]
    daily = pd.date_range if kind == "CRYPTOCURRENCY" else pd.bdate_range
    idx = daily(start, end - timedelta(days=1), tz="Asia/Kolkata")
    rng = np.random.default_rng(sum(map(ord, symbol)))
    steps = rng.standard_normal(len(idx)) * vol / np.sqrt(252)
    path = np.exp(np.cumsum(steps))
    close = path / path[-1] * last
    wiggle = 1 + np.abs(rng.standard_normal(len(idx))) * vol / np.sqrt(252) * 0.6
    volume = 0 if kind in ("CURRENCY", "MUTUALFUND") else rng.integers(1_000_000, 5_000_000, len(idx))
    return pd.DataFrame({"Open": close, "High": close * wiggle, "Low": close / wiggle, "Close": close, "Adj Close": close, "Volume": volume,
                         "Dividends": 0.0, "Stock Splits": 0.0}, index=idx)


def expiries() -> list[str]:
    return [(date.today() + timedelta(days=d)).isoformat() for d in (7, 35, 91, 182)]


def smile_vol(strike: float, spot: float) -> float:
    """The volatility the fake market uses at each strike: a plain downward skew."""
    return 0.26 - 0.18 * np.log(strike / spot)


def chain(symbol: str, expiry: str) -> SimpleNamespace:
    """European prices from this app's own engine at `smile_vol`, with a narrow bid-ask spread around them."""
    spot = LISTINGS[symbol][5]
    T = (date.fromisoformat(expiry) - date.today()).days / 365
    sides = {}
    for side in ("call", "put"):
        rows = []
        for strike in np.arange(0.6 * spot, 1.4 * spot + 1e-9, spot * 0.05):
            fair = bs.bs_price(spot, strike, T, RATE, smile_vol(strike, spot), 0.0, side)
            rows.append({"contractSymbol": f"{symbol}{side[0]}{strike:.0f}", "strike": round(float(strike), 2), "bid": fair * 0.995, "ask": fair * 1.005,
                         "lastPrice": fair, "volume": 120, "openInterest": 900, "impliedVolatility": 0.0, "lastTradeDate": pd.Timestamp("2026-12-24", tz="UTC")})
        sides[side] = pd.DataFrame(rows)
    return SimpleNamespace(calls=sides["call"], puts=sides["put"])


class FakeYahoo:
    def __init__(self):
        self.requests: list[tuple] = []       # ("search", query, fuzzy), ("lookup", query, method), ("history", symbol), ...
        self.fail: Exception | None = None    # raised by every request while set
        self.search_fail: Exception | None = None
        self.refuse_options = False           # Yahoo rejects the options token; yfinance then reports an empty list
        self.typos = {"mircosoft": [], "appel": ["AAPL"]}

    def count(self, kind: str) -> int:
        return sum(1 for request in self.requests if request[0] == kind)

    def _guard(self, *request) -> None:
        self.requests.append(request)
        error = self.fail or (self.search_fail if request[0] in ("search", "lookup") else None)
        if error is not None:
            raise error

    @staticmethod
    def matches(query: str) -> list[str]:
        words = query.lower().split()
        return [s for s, row in LISTINGS.items() if all(w in f"{s} {row[0]}".lower() for w in words)]

    def install(self, monkeypatch) -> None:
        fake = self

        class Search:
            def __init__(self, query, max_results=8, enable_fuzzy_query=False, **options):
                fake._guard("search", query, enable_fuzzy_query)
                hits = fake.typos.get(query.lower(), []) if enable_fuzzy_query else fake.matches(query)[:7]
                self.quotes = [{"symbol": s, "shortname": LISTINGS[s][0].upper()[:20], "longname": LISTINGS[s][0], "quoteType": LISTINGS[s][1],
                                "exchange": LISTINGS[s][2], "exchDisp": LISTINGS[s][3]} for s in hits]

        class Lookup:
            def __init__(self, query, **options):
                self.query = query

            def __getattr__(self, method):
                if not method.startswith("get_"):
                    raise AttributeError(method)
                wanted = {"get_all": None, "get_stock": "EQUITY", "get_etf": "ETF", "get_index": "INDEX", "get_currency": "CURRENCY",
                          "get_cryptocurrency": "CRYPTOCURRENCY", "get_future": "FUTURE"}[method]

                def fetch(count=25):
                    fake._guard("lookup", self.query, method)
                    hits = [s for s in fake.matches(self.query) if wanted in (None, LISTINGS[s][1])]
                    # The real frame has lower-case types and leaves the name empty for some rows.
                    return pd.DataFrame({"shortName": [LISTINGS[s][0] if i else np.nan for i, s in enumerate(hits)], "quoteType": [LISTINGS[s][1].lower() for s in hits],
                                         "exchange": [LISTINGS[s][2] for s in hits], "regularMarketPrice": [LISTINGS[s][5] for s in hits]},
                                        index=pd.Index(hits, name="symbol"))
                return fetch

        class Ticker:
            def __init__(self, symbol):
                self.symbol = symbol
                self._underlying = {}

            def history(self, start, end, **options):
                fake._guard("history", self.symbol)
                if self.symbol not in LISTINGS:
                    raise Exception(f"${self.symbol}: possibly delisted; no timezone found")
                return history(self.symbol, date.fromisoformat(start), date.fromisoformat(end))

            @property
            def history_metadata(self):
                name, kind, code, display, currency, *_ = LISTINGS[self.symbol]
                return {"currency": currency, "instrumentType": kind, "exchangeName": code, "fullExchangeName": display, "longName": name}

            @property
            def options(self):
                fake._guard("expiries", self.symbol)
                if fake.refuse_options:
                    return ()
                self._underlying = {"symbol": self.symbol}
                return tuple(expiries()) if self.symbol in OPTIONABLE else ()

            def option_chain(self, expiry):
                fake._guard("chain", self.symbol, expiry)
                return chain(self.symbol, expiry)

            @property
            def info(self):
                raise AssertionError("The app must not need Ticker.info, which Yahoo limits heavily")

        monkeypatch.setattr(yf, "Search", Search)
        monkeypatch.setattr(yf, "Lookup", Lookup)
        monkeypatch.setattr(yf, "Ticker", Ticker)
