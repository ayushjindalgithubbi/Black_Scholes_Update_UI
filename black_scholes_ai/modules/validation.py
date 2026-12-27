"""Runtime cross-checks that the UI can display as validation badges.

Each check returns True, False, or None when the inputs leave nothing to test. The checks judge the engine, so they must
not fail just because the inputs are extreme: the finite-difference step follows the scale of the option, and implied
volatility is only solved where the premium still responds to volatility.
"""
from __future__ import annotations

import math

from .black_scholes import bs_price, implied_volatility, put_call_parity_residual
from .greeks import greeks

MAX_STEP = 0.01             # largest price bump for the finite difference
MIN_RELATIVE_VEGA = 1e-8    # below this share of the price, the premium no longer pins down one volatility


def run_checks(S, K, T, r, sigma, q=0.0) -> dict[str, bool | None]:
    results: dict[str, bool | None] = {}
    c = bs_price(S, K, T, r, sigma, q, "call")
    p = bs_price(S, K, T, r, sigma, q, "put")
    g = greeks(S, K, T, r, sigma, q, "call") if T > 0 and sigma > 0 else None
    results["Put-call parity"] = bool(abs(put_call_parity_residual(S, K, T, r, sigma, q)) < 1e-6)
    if g and c > 1e-8 and g["vega"] * 100 > S * MIN_RELATIVE_VEGA:
        iv = implied_volatility(c, S, K, T, r, q, "call")
        results["Implied vol round-trip"] = iv is not None and bool(abs(iv - sigma) < 1e-4)
    else:
        results["Implied vol round-trip"] = None
    if g:
        h = min(MAX_STEP, 0.01 * S * sigma * math.sqrt(T))
        fd_delta = (bs_price(S + h, K, T, r, sigma, q, "call") - bs_price(S - h, K, T, r, sigma, q, "call")) / (2 * h)
        results["Delta vs finite difference"] = bool(abs(g["delta"] - fd_delta) < 1e-4)
    else:
        results["Delta vs finite difference"] = None
    results["Non-negative premiums"] = bool(c >= 0 and p >= 0)
    return results
