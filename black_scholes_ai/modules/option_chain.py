"""Option-chain retrieval. Missing or partial data is reported, never filled in."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf

from .black_scholes import implied_volatility
from .market_data import MarketDataError, call_with_retries, check_options_answer, normalise_ticker

MAX_SPREAD = 0.5            # quotes whose bid-ask spread exceeds half the midpoint say little about value
SMILE_RANGE = (0.7, 1.3)    # strikes shown, as a multiple of the underlying price


def get_chain(ticker: str, expiry: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (calls, puts). Raises MarketDataError with kind 'network', 'timeout', 'refused' or 'no_options'."""
    ticker = normalise_ticker(ticker)

    def _request():
        source = yf.Ticker(ticker)
        try:
            return source.option_chain(expiry)
        except ValueError:      # yfinance: "Expiration cannot be found", which it also says after a refused request
            check_options_answer(source, ticker)
            raise

    chain = call_with_retries(_request, f"{ticker} options for {expiry}")
    calls, puts = getattr(chain, "calls", None), getattr(chain, "puts", None)
    if calls is None or puts is None or (calls.empty and puts.empty):
        raise MarketDataError(f"No option chain returned for {ticker} at expiry {expiry}", kind="no_options")
    for df in (calls, puts):
        if "strike" not in df.columns:
            raise MarketDataError(f"Option chain for {ticker} has no strike column", kind="no_options")
    return calls, puts


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def market_premium(chain: pd.DataFrame | None, strike: float) -> float | None:
    """Bid/ask mid when both are quoted, otherwise last trade. None when neither is usable."""
    if chain is None or chain.empty:
        return None
    rows = chain[np.isclose(chain["strike"].astype(float), float(strike))]
    if rows.empty:
        return None
    row = rows.iloc[0]
    bid, ask, last = _num(row.get("bid")), _num(row.get("ask")), _num(row.get("lastPrice"))
    if bid and ask and bid > 0 and ask > 0:
        return (bid + ask) / 2
    if last and last > 0:
        return last
    return None


def nearest_strikes(chain: pd.DataFrame, spot: float, n: int = 15) -> list[float]:
    if chain.empty:
        return []
    strikes = sorted(chain["strike"].dropna().unique().tolist(), key=lambda k: abs(k - spot))
    return sorted(strikes[:n])


@dataclass(frozen=True)
class Quote:
    """One listed contract as the provider reported it. Missing fields stay None."""
    bid: float | None
    ask: float | None
    last: float | None
    volume: float | None
    open_interest: float | None
    last_trade: pd.Timestamp | None

    @property
    def has_market(self) -> bool:
        return bool(self.bid and self.ask and self.bid > 0 and self.ask > 0)

    @property
    def traded(self) -> str:
        return f" on {self.last_trade:%d %b %Y}" if self.last_trade is not None else ""

    @property
    def activity(self) -> str:
        parts = [f"{label} {value:,.0f}" for label, value in (("volume", self.volume), ("open interest", self.open_interest)) if value]
        return ", ".join(parts) or "no volume reported"


def quote_for(chain: pd.DataFrame, strike: float) -> Quote:
    rows = chain[np.isclose(chain["strike"].astype(float), float(strike))]
    if rows.empty:
        return Quote(None, None, None, None, None, None)
    row = rows.iloc[0]
    stamp = pd.to_datetime(row.get("lastTradeDate"), errors="coerce")
    return Quote(_num(row.get("bid")), _num(row.get("ask")), _num(row.get("lastPrice")), _num(row.get("volume")),
                 _num(row.get("openInterest")), None if pd.isna(stamp) else stamp)


def implied_smile(calls: pd.DataFrame, puts: pd.DataFrame, spot: float, T: float, r: float, q: float = 0.0) -> pd.DataFrame:
    """Implied volatility per strike, solved by this app's engine from listed prices.

    Uses out-of-the-money contracts only (puts below the price, calls above), because their price is all time value.
    Contracts without a usable price, with a very wide spread, or whose price breaks no-arbitrage limits are left out.
    """
    points = []
    for side, chain in (("put", puts), ("call", calls)):
        if chain is None or chain.empty or T <= 0:
            continue
        for strike in chain["strike"].dropna().astype(float).unique():
            outside = strike >= spot if side == "put" else strike < spot
            if outside or not SMILE_RANGE[0] * spot <= strike <= SMILE_RANGE[1] * spot:
                continue
            quote, premium = quote_for(chain, strike), market_premium(chain, strike)
            if premium is None or (quote.has_market and quote.ask - quote.bid > MAX_SPREAD * premium):
                continue
            sigma = implied_volatility(premium, spot, strike, T, r, q, side)
            if sigma is not None:
                points.append({"strike": strike, "implied": sigma * 100.0, "side": side})
    return pd.DataFrame(points, columns=["strike", "implied", "side"]).sort_values("strike", ignore_index=True)


def implied_carry(calls: pd.DataFrame, puts: pd.DataFrame, spot: float, T: float) -> float | None:
    """Interest minus dividends (r - q, per year) that listed calls and puts agree on.

    Put-call parity says a call and a put cost the same when the strike equals the forward price. The strike where
    their midpoints cross is therefore the market's forward F, and ln(F / S) / T is the carry built into it. Needs
    two-sided quotes around the crossing, otherwise returns None. American exercise adds a small bias.
    """
    if T <= 0 or spot <= 0 or calls is None or puts is None or calls.empty or puts.empty:
        return None
    strikes = sorted(set(calls["strike"].dropna().astype(float)) & set(puts["strike"].dropna().astype(float)))
    points = []
    for strike in strikes:
        if 0.85 * spot <= strike <= 1.15 * spot:
            call, put = quote_for(calls, strike), quote_for(puts, strike)
            if call.has_market and put.has_market:
                points.append((strike, (call.bid + call.ask) / 2 - (put.bid + put.ask) / 2))
    for (k1, d1), (k2, d2) in zip(points, points[1:]):
        if d1 >= 0 > d2:                      # call minus put falls as the strike rises, so there is one crossing
            forward = k1 + (k2 - k1) * d1 / (d1 - d2)
            return math.log(forward / spot) / T
    return None
