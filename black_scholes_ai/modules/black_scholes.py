"""Black-Scholes-Merton pricing for European options (continuous dividend yield q)."""
from __future__ import annotations

import math

from scipy.stats import norm
from scipy.optimize import brentq

OPTION_TYPES = ("call", "put")


class InputError(ValueError):
    """Raised when pricing inputs are invalid."""


def validate_inputs(S, K, T, r, sigma, q=0.0, option_type="call"):
    if option_type not in OPTION_TYPES:
        raise InputError(f"option_type must be 'call' or 'put', got {option_type!r}")
    for name, val in (("S", S), ("K", K), ("T", T), ("r", r), ("sigma", sigma), ("q", q)):
        if val is None or not math.isfinite(val):
            raise InputError(f"{name} must be a finite number")
    if S <= 0 or K <= 0:
        raise InputError("Underlying price and strike must be positive")
    if T < 0:
        raise InputError("Time to expiry cannot be negative")
    if sigma < 0:
        raise InputError("Volatility cannot be negative")


def d1_d2(S, K, T, r, sigma, q=0.0):
    """Return (d1, d2). Requires T > 0 and sigma > 0."""
    if T <= 0 or sigma <= 0:
        raise InputError("d1/d2 require T > 0 and sigma > 0")
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def bs_price(S, K, T, r, sigma, q=0.0, option_type="call"):
    """European option premium. Handles T=0 and sigma=0 edge cases exactly."""
    validate_inputs(S, K, T, r, sigma, q, option_type)
    sign = 1.0 if option_type == "call" else -1.0
    if T == 0:
        return max(sign * (S - K), 0.0)
    if sigma == 0:
        fwd = S * math.exp(-q * T) - K * math.exp(-r * T)
        return max(sign * fwd, 0.0)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    if option_type == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def intrinsic_value(S, K, option_type="call"):
    return max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)


def moneyness(S, K, option_type="call", tol=0.005):
    """Classify as ITM / ATM / OTM using a +/-0.5% band around the strike."""
    ratio = S / K
    if abs(ratio - 1) <= tol:
        return "ATM"
    if option_type == "call":
        return "ITM" if S > K else "OTM"
    return "ITM" if S < K else "OTM"


def break_even(K, premium, option_type="call"):
    return K + premium if option_type == "call" else K - premium


def put_call_parity_residual(S, K, T, r, sigma, q=0.0):
    """C - P - (S e^{-qT} - K e^{-rT}). Should be ~0 for a correct implementation."""
    c = bs_price(S, K, T, r, sigma, q, "call")
    p = bs_price(S, K, T, r, sigma, q, "put")
    return (c - p) - (S * math.exp(-q * T) - K * math.exp(-r * T))


def implied_volatility(price, S, K, T, r, q=0.0, option_type="call", lo=1e-6, hi=5.0):
    """Solve for sigma that reproduces the observed premium. Returns None if no solution."""
    if price is None or not math.isfinite(price) or price <= 0 or T <= 0:
        return None
    disc_q, disc_r = math.exp(-q * T), math.exp(-r * T)
    if option_type == "call":
        lower, upper = max(S * disc_q - K * disc_r, 0.0), S * disc_q
    else:
        lower, upper = max(K * disc_r - S * disc_q, 0.0), K * disc_r
    if not (lower < price < upper):
        return None  # violates no-arbitrage bounds
    f = lambda s: bs_price(S, K, T, r, s, q, option_type) - price
    try:
        if f(lo) * f(hi) > 0:
            return None
        return brentq(f, lo, hi, xtol=1e-10, maxiter=500)
    except (ValueError, RuntimeError):
        return None
