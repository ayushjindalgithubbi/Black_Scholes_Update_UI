"""Option strategy payoffs at expiry, break-evens and profit limits.

Conventions
  - Everything is per one unit of the underlying. Multiply by a lot size outside this module.
  - quantity is +1 for bought and -1 for sold. A stock leg's `price` is what the shares cost.
  - Profit at expiry = value of all legs at expiry - what they cost. Financing, commissions and tax are left out.

At expiry every strategy is a piecewise-linear function of the underlying with kinks only at the strikes. Break-evens
and profit limits are therefore solved exactly from the kinks and the two outer slopes, never read off a chart grid.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import vectorized as vec
from .black_scholes import InputError

LEG_KINDS = ("call", "put", "stock")


@dataclass(frozen=True)
class Leg:
    kind: str                      # "call", "put" or "stock"
    quantity: float                # +1 bought, -1 sold
    price: float                   # premium per unit, or the share price for a stock leg
    strike: float | None = None    # None for stock

    def __post_init__(self) -> None:
        if self.kind not in LEG_KINDS:
            raise InputError(f"Unknown leg type: {self.kind!r}")
        if self.kind != "stock" and (self.strike is None or not math.isfinite(self.strike) or self.strike <= 0):
            raise InputError("Option legs need a positive strike")
        if not math.isfinite(self.price) or self.price < 0:
            raise InputError("Prices and premiums cannot be negative")
        if not math.isfinite(self.quantity) or self.quantity == 0:
            raise InputError("Quantity must be a non-zero number")

    def value_at_expiry(self, underlying: ArrayLike) -> NDArray:
        s = np.asarray(underlying, dtype=float)
        if self.kind == "call":
            return self.quantity * np.maximum(s - self.strike, 0.0)
        if self.kind == "put":
            return self.quantity * np.maximum(self.strike - s, 0.0)
        return self.quantity * s

    def label(self) -> str:
        side = "Buy" if self.quantity > 0 else "Sell"
        return f"{side} shares" if self.kind == "stock" else f"{side} {self.kind}"


def payoff_at_expiry(legs: Iterable[Leg], underlying: ArrayLike) -> NDArray:
    """What the position is worth at expiry, before subtracting its cost."""
    s = np.asarray(underlying, dtype=float)
    return sum((leg.value_at_expiry(s) for leg in legs), np.zeros_like(s))


def total_cost(legs: Iterable[Leg]) -> float:
    """Cash paid to open the position, shares included. Negative means cash was received."""
    return float(sum(leg.quantity * leg.price for leg in legs))


def net_premium(legs: Iterable[Leg]) -> float:
    """Option premium paid (positive) or received (negative). Shares are excluded."""
    return float(sum(leg.quantity * leg.price for leg in legs if leg.kind != "stock"))


def profit_at_expiry(legs: Sequence[Leg], underlying: ArrayLike) -> NDArray:
    return payoff_at_expiry(legs, underlying) - total_cost(legs)


def _kinks(legs: Sequence[Leg]) -> list[float]:
    """The points where the profit line can bend: zero and every strike."""
    return [0.0] + sorted({float(leg.strike) for leg in legs if leg.strike is not None})


def _upper_slope(legs: Sequence[Leg]) -> float:
    """Slope of the profit line above the highest strike."""
    return float(sum(leg.quantity for leg in legs if leg.kind in ("call", "stock")))


def break_evens(legs: Sequence[Leg], tol: float = 1e-9) -> list[float]:
    """Underlying prices where profit at expiry is exactly zero, in ascending order."""
    nodes = _kinks(legs)
    values = [float(v) for v in profit_at_expiry(legs, np.array(nodes))]
    roots: list[float] = []
    for (a, fa), (b, fb) in zip(zip(nodes, values), zip(nodes[1:], values[1:])):
        if abs(fa) <= tol:
            roots.append(a)
        elif abs(fb) > tol and fa * fb < 0:
            roots.append(a + (b - a) * fa / (fa - fb))
    last, f_last, slope = nodes[-1], values[-1], _upper_slope(legs)
    if abs(f_last) <= tol:
        roots.append(last)
    elif slope != 0 and f_last * slope < 0:
        roots.append(last - f_last / slope)
    return sorted({round(root, 10) for root in roots if root > 0})


def profit_limits(legs: Sequence[Leg]) -> tuple[float, float]:
    """(maximum profit, maximum loss as a negative number). Infinite when the position is open-ended."""
    values = [float(v) for v in profit_at_expiry(legs, np.array(_kinks(legs)))]
    slope = _upper_slope(legs)
    best = math.inf if slope > 0 else max(values)
    worst = -math.inf if slope < 0 else min(values)
    return best, worst


def theoretical_profit(legs: Sequence[Leg], underlying: ArrayLike, T: float, r: float, sigma: float,
                       q: float = 0.0) -> NDArray:
    """Black-Scholes profit if the underlying traded at each price with T years left. T = 0 equals profit at expiry."""
    s = np.asarray(underlying, dtype=float)
    value = np.zeros_like(s)
    for leg in legs:
        value = value + leg.quantity * (s if leg.kind == "stock" else vec.price(s, leg.strike, T, r, sigma, q, leg.kind))
    return value - total_cost(legs)


# --- Templates ----------------------------------------------------------------------------------

PremiumFn = Callable[[str, float], float]   # (option type, strike) -> premium


@dataclass(frozen=True)
class Template:
    key: str
    name: str
    view: str                       # the market view the position expresses
    summary: str
    strikes: tuple[str, ...]        # labels for the strikes it needs, lowest first
    build: Callable[[float, Sequence[float], PremiumFn], list[Leg]]

    def legs(self, spot: float, strikes: Sequence[float], premium: PremiumFn) -> list[Leg]:
        if len(strikes) != len(self.strikes):
            raise InputError(f"{self.name} needs {len(self.strikes)} strike(s)")
        if any(low >= high for low, high in zip(strikes, strikes[1:])):
            raise InputError("The lower strike must be below the higher strike")
        return self.build(spot, strikes, premium)


def _single(kind: str, quantity: float):
    return lambda spot, k, premium: [Leg(kind, quantity, premium(kind, k[0]), k[0])]


TEMPLATES: dict[str, Template] = {t.key: t for t in (
    Template("long_call", "Long call", "Bullish",
             "Pays off when the underlying rises past the strike by more than the premium. Loss is limited to the premium.",
             ("Strike",), _single("call", 1)),
    Template("long_put", "Long put", "Bearish",
             "Pays off when the underlying falls below the strike by more than the premium. Loss is limited to the premium.",
             ("Strike",), _single("put", 1)),
    Template("short_call", "Short call", "Neutral to bearish",
             "Keeps the premium if the underlying stays below the strike. The possible loss has no upper limit.",
             ("Strike",), _single("call", -1)),
    Template("short_put", "Short put", "Neutral to bullish",
             "Keeps the premium if the underlying stays above the strike. Losses grow as the underlying falls towards zero.",
             ("Strike",), _single("put", -1)),
    Template("covered_call", "Covered call", "Neutral to mildly bullish",
             "Own the shares and sell a call. The premium cushions a fall, and gains stop at the strike.",
             ("Call strike",),
             lambda spot, k, premium: [Leg("stock", 1, spot), Leg("call", -1, premium("call", k[0]), k[0])]),
    Template("protective_put", "Protective put", "Bullish with a floor",
             "Own the shares and buy a put. The put sets a floor under losses, and the upside stays open.",
             ("Put strike",),
             lambda spot, k, premium: [Leg("stock", 1, spot), Leg("put", 1, premium("put", k[0]), k[0])]),
    Template("bull_call_spread", "Bull call spread", "Moderately bullish",
             "Buy the lower-strike call and sell the higher one. Costs less than a long call, with a capped gain.",
             ("Lower strike (buy)", "Higher strike (sell)"),
             lambda spot, k, premium: [Leg("call", 1, premium("call", k[0]), k[0]),
                                       Leg("call", -1, premium("call", k[1]), k[1])]),
    Template("bear_put_spread", "Bear put spread", "Moderately bearish",
             "Buy the higher-strike put and sell the lower one. Costs less than a long put, with a capped gain.",
             ("Lower strike (sell)", "Higher strike (buy)"),
             lambda spot, k, premium: [Leg("put", 1, premium("put", k[1]), k[1]),
                                       Leg("put", -1, premium("put", k[0]), k[0])]),
    Template("long_straddle", "Long straddle", "Large move, either direction",
             "Buy a call and a put at the same strike. Profits from a big move either way and loses if the price sits still.",
             ("Strike",),
             lambda spot, k, premium: [Leg("call", 1, premium("call", k[0]), k[0]),
                                       Leg("put", 1, premium("put", k[0]), k[0])]),
    Template("long_strangle", "Long strangle", "Very large move, either direction",
             "Buy a put below the price and a call above it. Cheaper than a straddle, and it needs a bigger move.",
             ("Put strike", "Call strike"),
             lambda spot, k, premium: [Leg("put", 1, premium("put", k[0]), k[0]),
                                       Leg("call", 1, premium("call", k[1]), k[1])]),
)}
