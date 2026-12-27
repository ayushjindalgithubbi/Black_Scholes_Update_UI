"""Grid generators for sensitivity curves and 3D surfaces. Pure math, no I/O.

Every grid is indexed [y, x] so it can go straight into a Plotly surface with x along the columns.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import vectorized as vec


def _mesh(x: ArrayLike, y: ArrayLike) -> tuple[NDArray, NDArray]:
    return np.meshgrid(np.asarray(x, dtype=float), np.asarray(y, dtype=float))


def price_grid(K, T, r, sigma, q, option_type, S_values, sigma_values):
    """Premium with volatility down the rows and underlying price across the columns. `sigma` is unused and kept
    so existing callers do not break."""
    S, V = _mesh(S_values, sigma_values)
    return vec.price(S, K, T, r, V, q, option_type)


def strike_price_grid(T, r, sigma, q, option_type, S_values, K_values):
    """Premium with underlying price down the rows and strike across the columns."""
    K, S = _mesh(K_values, S_values)
    return vec.price(S, K, T, r, sigma, q, option_type)


def time_vol_grid(S, K, r, q, option_type, T_values, sigma_values):
    """Premium with volatility down the rows and time to expiry across the columns."""
    T, V = _mesh(T_values, sigma_values)
    return vec.price(S, K, T, r, V, q, option_type)


def greek_grid(greek_name, K, T, r, sigma, q, option_type, S_values, sigma_values):
    """One Greek with volatility down the rows and underlying price across the columns."""
    S, V = _mesh(S_values, sigma_values)
    return vec.greek(greek_name, S, K, T, r, V, q, option_type)


def greek_time_grid(greek_name, K, r, sigma, q, option_type, S_values, T_values):
    """One Greek with time to expiry down the rows and underlying price across the columns."""
    S, T = _mesh(S_values, T_values)
    return vec.greek(greek_name, S, K, T, r, sigma, q, option_type)
