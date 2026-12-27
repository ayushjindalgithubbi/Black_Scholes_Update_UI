"""Analytical Greeks for European options.

Units (consistent across the app):
  delta  - change in premium per 1 unit of underlying
  gamma  - change in delta per 1 unit of underlying
  theta  - change in premium per calendar day
  vega   - change in premium per 1 volatility percentage point (0.01 of sigma)
  rho    - change in premium per 1 interest-rate percentage point (0.01 of r)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import norm

from .black_scholes import InputError, d1_d2, validate_inputs


def greeks(S, K, T, r, sigma, q=0.0, option_type="call"):
    validate_inputs(S, K, T, r, sigma, q, option_type)
    if T == 0 or sigma == 0:
        # At expiry or zero vol the Greeks are degenerate; return the limiting delta and zeros.
        fwd = S * math.exp(-q * T) - K * math.exp(-r * T)
        if T == 0:
            itm = (S > K) if option_type == "call" else (S < K)
            delta = (1.0 if itm else 0.0) if option_type == "call" else (-1.0 if itm else 0.0)
        else:
            if option_type == "call":
                delta = math.exp(-q * T) if fwd > 0 else 0.0
            else:
                delta = -math.exp(-q * T) if fwd < 0 else 0.0
        return {"delta": delta, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}

    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    pdf_d1 = norm.pdf(d1)
    sqrt_t = math.sqrt(T)

    gamma = dq * pdf_d1 / (S * sigma * sqrt_t)
    vega = S * dq * pdf_d1 * sqrt_t / 100.0

    common_theta = -S * dq * pdf_d1 * sigma / (2 * sqrt_t)
    if option_type == "call":
        delta = dq * norm.cdf(d1)
        theta = common_theta - r * K * dr * norm.cdf(d2) + q * S * dq * norm.cdf(d1)
        rho = K * T * dr * norm.cdf(d2) / 100.0
    else:
        delta = dq * (norm.cdf(d1) - 1.0)
        theta = common_theta + r * K * dr * norm.cdf(-d2) - q * S * dq * norm.cdf(-d1)
        rho = -K * T * dr * norm.cdf(-d2) / 100.0

    return {
        "delta": delta,
        "gamma": gamma,
        "theta": theta / 365.0,
        "vega": vega,
        "rho": rho,
    }


@dataclass(frozen=True)
class GreekInfo:
    symbol: str
    unit: str
    definition: str
    formula: str     # LaTeX, matching the code above


GREEK_INFO: dict[str, GreekInfo] = {
    "delta": GreekInfo("Δ", "per 1.00 move in the underlying",
                       "How much the premium moves when the underlying moves by 1. It is also the number of units of the "
                       "underlying that hedges one option.",
                       r"\Delta_{call} = e^{-qT} N(d_1), \quad \Delta_{put} = -e^{-qT} N(-d_1)"),
    "gamma": GreekInfo("Γ", "change in delta per 1.00 move",
                       "How fast delta itself changes. It peaks near the strike and grows as expiry approaches, which is when "
                       "a delta hedge needs the most attention.",
                       r"\Gamma = \frac{e^{-qT} N'(d_1)}{S \sigma \sqrt{T}}"),
    "theta": GreekInfo("Θ", "per calendar day",
                       "How much value the option gains or loses as one calendar day passes and nothing else changes.",
                       r"\Theta_{call} = \frac{1}{365}\left[-\frac{S e^{-qT} N'(d_1) \sigma}{2\sqrt{T}} "
                       r"- r K e^{-rT} N(d_2) + q S e^{-qT} N(d_1)\right]"),
    "vega": GreekInfo("ν", "per 1 volatility point",
                      "How much the premium moves when volatility rises by one percentage point. It is largest at the money "
                      "and for longer expiries.",
                      r"\nu = \frac{1}{100} S e^{-qT} N'(d_1) \sqrt{T}"),
    "rho": GreekInfo("ρ", "per 1 interest-rate point",
                     "How much the premium moves when the risk-free rate rises by one percentage point. Calls gain and puts "
                     "lose, and the effect grows with time to expiry.",
                     r"\rho_{call} = \frac{1}{100} K T e^{-rT} N(d_2), \quad \rho_{put} = -\frac{1}{100} K T e^{-rT} N(-d_2)"),
}


def format_greek(value: float) -> str:
    """Four decimals, or three significant digits when the value is too small for that (gamma of a large index)."""
    if value and abs(value) < 0.01:
        decimals = min(12, 2 - math.floor(math.log10(abs(value))))
        return f"{value:.{decimals}f}"
    return f"{value:,.4f}"


def explain(name: str, value: float) -> str:
    """Plain-English interpretation of a Greek value."""
    size, up = format_greek(abs(value)), value >= 0
    if name == "delta":
        return f"If the underlying rises by 1, the premium {'rises' if up else 'falls'} by about {size}."
    if name == "gamma":
        return f"If the underlying rises by 1, delta rises by about {size}."
    if name == "theta":
        # Deep in-the-money puts, and calls on high-dividend underlyings, can gain value as time passes.
        return f"The option {'gains' if value > 0 else 'loses'} about {size} of premium per calendar day, all else equal."
    if name == "vega":
        return f"If volatility rises by 1 percentage point, the premium rises by about {size}."
    if name == "rho":
        return f"If interest rates rise by 1 percentage point, the premium {'rises' if up else 'falls'} by about {size}."
    raise InputError(f"Unknown Greek: {name}")
