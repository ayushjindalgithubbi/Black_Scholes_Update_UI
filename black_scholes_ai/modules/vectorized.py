"""Array versions of the scalar engine, used for curves, surfaces and playback.

The formulas, units and edge cases are the ones in black_scholes.py and greeks.py. Those scalar functions stay the
reference: tests/test_vectorized.py checks every function here against them, point by point.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

from .black_scholes import OPTION_TYPES, InputError

GREEK_NAMES = ("delta", "gamma", "theta", "vega", "rho")
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _prepare(S, K, T, r, sigma, q, option_type) -> tuple[NDArray, ...]:
    """Broadcast the inputs to one shape and apply the same validation as black_scholes.validate_inputs."""
    if option_type not in OPTION_TYPES:
        raise InputError(f"option_type must be 'call' or 'put', got {option_type!r}")
    arrays = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (S, K, T, r, sigma, q)))
    if not all(np.isfinite(a).all() for a in arrays):
        raise InputError("Inputs must be finite numbers")
    S, K, T, r, sigma, q = arrays
    if (S <= 0).any() or (K <= 0).any():
        raise InputError("Underlying price and strike must be positive")
    if (T < 0).any():
        raise InputError("Time to expiry cannot be negative")
    if (sigma < 0).any():
        raise InputError("Volatility cannot be negative")
    return S, K, T, r, sigma, q


def _d1_d2(S, K, T, r, sigma, q) -> tuple[NDArray, NDArray]:
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def price(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike, q: ArrayLike = 0.0,
          option_type: str = "call") -> NDArray:
    """European premium for every broadcast combination of inputs."""
    S, K, T, r, sigma, q = _prepare(S, K, T, r, sigma, q, option_type)
    sign = 1.0 if option_type == "call" else -1.0
    pv_spot, pv_strike = S * np.exp(-q * T), K * np.exp(-r * T)
    # Covers sigma = 0 (discounted forward intrinsic) and T = 0 (both discounts are 1, so plain intrinsic).
    out = np.array(np.maximum(sign * (pv_spot - pv_strike), 0.0))   # np.array keeps scalar inputs assignable below
    live = (T > 0) & (sigma > 0)
    if live.any():
        d1, d2 = _d1_d2(S[live], K[live], T[live], r[live], sigma[live], q[live])
        out[live] = sign * (pv_spot[live] * ndtr(sign * d1) - pv_strike[live] * ndtr(sign * d2))
    return out


def greeks(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike, q: ArrayLike = 0.0,
           option_type: str = "call") -> dict[str, NDArray]:
    """All five Greeks. Units match greeks.py: theta per calendar day, vega per vol point, rho per rate point."""
    S, K, T, r, sigma, q = _prepare(S, K, T, r, sigma, q, option_type)
    sign = 1.0 if option_type == "call" else -1.0
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    out = {name: np.zeros(S.shape) for name in GREEK_NAMES}
    # Degenerate limit (T = 0 or sigma = 0): delta is a step function and the other Greeks are zero.
    in_the_money = sign * (S * dq - K * dr) > 0
    out["delta"] = np.array(np.where(in_the_money, sign * dq, 0.0))
    live = (T > 0) & (sigma > 0)
    if not live.any():
        return out
    S, K, T, r, sigma, q, dq, dr = (a[live] for a in (S, K, T, r, sigma, q, dq, dr))
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    pdf, sqrt_t = _INV_SQRT_2PI * np.exp(-0.5 * d1**2), np.sqrt(T)
    cdf_d1, cdf_d2 = ndtr(sign * d1), ndtr(sign * d2)
    out["delta"][live] = sign * dq * cdf_d1
    out["gamma"][live] = dq * pdf / (S * sigma * sqrt_t)
    out["vega"][live] = S * dq * pdf * sqrt_t / 100.0
    decay = -S * dq * pdf * sigma / (2.0 * sqrt_t)
    carry = sign * (q * S * dq * cdf_d1 - r * K * dr * cdf_d2)
    out["theta"][live] = (decay + carry) / 365.0
    out["rho"][live] = sign * K * T * dr * cdf_d2 / 100.0
    return out


def greek(name: str, S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike, q: ArrayLike = 0.0,
          option_type: str = "call") -> NDArray:
    if name not in GREEK_NAMES:
        raise InputError(f"Unknown Greek: {name}")
    return greeks(S, K, T, r, sigma, q, option_type)[name]
