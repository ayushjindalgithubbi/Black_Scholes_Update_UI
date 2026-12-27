"""Historical and rolling volatility from price series.

Everything annualises on 252 trading days unless `periods_per_year` says otherwise. The only instruments that
override it are cryptocurrencies, which have a bar every calendar day (see modules/instruments.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
WINDOWS = (20, 30, 60, 90, 252)
EWMA_LAMBDA = 0.94   # RiskMetrics daily decay factor


def log_returns(prices: pd.Series) -> pd.Series:
    prices = pd.Series(prices).astype(float).dropna()
    prices = prices[prices > 0]
    return np.log(prices / prices.shift(1)).dropna()


def annualised_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    returns = pd.Series(returns).dropna()
    if len(returns) < 2:
        return float("nan")
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def historical_volatility(prices: pd.Series, window: int | None = None, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised volatility of log returns, optionally over the last `window` observations."""
    rets = log_returns(prices)
    if window is not None:
        rets = rets.tail(window)
    return annualised_volatility(rets, periods_per_year)


def rolling_volatility(prices: pd.Series, window: int = 20, periods_per_year: int = TRADING_DAYS) -> pd.Series:
    rets = log_returns(prices)
    return rets.rolling(window).std(ddof=1) * np.sqrt(periods_per_year)


def annualised_return(prices: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate implied by the first and last observations."""
    p = pd.Series(prices).astype(float).dropna()
    if len(p) < 2 or p.iloc[0] <= 0:
        return float("nan")
    years = (len(p) - 1) / periods_per_year
    if years <= 0:
        return float("nan")
    return float((p.iloc[-1] / p.iloc[0]) ** (1 / years) - 1)


def ewma_volatility(prices: pd.Series, lam: float = EWMA_LAMBDA, periods_per_year: int = TRADING_DAYS) -> pd.Series:
    """Exponentially weighted volatility: var[t] = lam * var[t-1] + (1 - lam) * r[t]^2.

    The recursion is seeded with the first squared return, so early values are noisy. It reacts faster than an
    equal-weighted window and has no cliff when an old shock leaves the window.
    """
    if not 0 < lam < 1:
        raise ValueError("lam must lie strictly between 0 and 1")
    rets = log_returns(prices)
    variance = (rets**2).ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(variance * periods_per_year)


def parkinson_volatility(high: pd.Series, low: pd.Series, window: int | None = None,
                         periods_per_year: int = TRADING_DAYS) -> float:
    """Volatility from the daily high-low range (Parkinson, 1980): var = mean(ln(H/L)^2) / (4 ln 2).

    Uses intraday information that closing prices miss, but assumes continuous trading and no overnight gaps, so
    it usually reads below close-to-close volatility for stocks.
    """
    frame = pd.DataFrame({"h": pd.Series(high).astype(float), "l": pd.Series(low).astype(float)}).dropna()
    frame = frame[(frame["h"] > 0) & (frame["l"] > 0) & (frame["h"] >= frame["l"])]
    if window is not None:
        frame = frame.tail(window)
    if len(frame) < 2:
        return float("nan")
    daily_variance = (np.log(frame["h"] / frame["l"]) ** 2).mean() / (4.0 * np.log(2.0))
    return float(np.sqrt(daily_variance * periods_per_year))


def volatility_cone(prices: pd.Series, windows: tuple[int, ...] = WINDOWS,
                    periods_per_year: int = TRADING_DAYS) -> pd.DataFrame:
    """Range of realised volatility seen for each lookback window, with the latest reading alongside.

    `observations` counts the overlapping windows behind each row. Windows with no complete reading are left out
    instead of being filled in.
    """
    rows = []
    for window in windows:
        rolling = rolling_volatility(prices, window, periods_per_year).dropna()
        if rolling.empty:
            continue
        low, q1, median, q3, high = np.percentile(rolling, [0, 25, 50, 75, 100])
        rows.append({"window": window, "min": low, "p25": q1, "median": median, "p75": q3, "max": high,
                     "current": float(rolling.iloc[-1]), "observations": int(len(rolling))})
    columns = ["window", "min", "p25", "median", "p75", "max", "current", "observations"]
    return pd.DataFrame(rows, columns=columns)


def percentile_rank(series: pd.Series, value: float) -> float:
    """Share of observations at or below `value`, in percent."""
    clean = pd.Series(series).dropna()
    if clean.empty or value != value:
        return float("nan")
    return float((clean <= value).mean() * 100.0)


def drawdown(prices: pd.Series) -> pd.Series:
    """Decline from the running peak, as a fraction (0 at a new high, -0.25 when 25% below it)."""
    p = pd.Series(prices).astype(float).dropna()
    return p / p.cummax() - 1.0
