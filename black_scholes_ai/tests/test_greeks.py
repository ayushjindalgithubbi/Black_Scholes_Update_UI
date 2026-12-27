import math

import pytest

from modules.black_scholes import bs_price
from modules.greeks import greeks
from modules.volatility import annualised_volatility, historical_volatility, rolling_volatility, log_returns
import pandas as pd
import numpy as np


def test_atm_call_greeks_reference():
    g = greeks(100, 100, 1, 0.05, 0.2, 0, "call")
    assert g["delta"] == pytest.approx(0.6368, abs=1e-4)
    assert g["gamma"] == pytest.approx(0.0188, abs=1e-4)
    assert g["vega"] == pytest.approx(0.3752, abs=1e-4)      # per 1 vol point
    assert g["rho"] == pytest.approx(0.5323, abs=1e-4)       # per 1 rate point
    assert g["theta"] == pytest.approx(-0.01757, abs=1e-4)   # per calendar day


def test_put_call_delta_relation():
    c = greeks(100, 95, 0.5, 0.03, 0.3, 0.01, "call")["delta"]
    p = greeks(100, 95, 0.5, 0.03, 0.3, 0.01, "put")["delta"]
    # call delta - put delta = exp(-qT) for any strike
    assert c - p == pytest.approx(math.exp(-0.01 * 0.5), abs=1e-10)


@pytest.mark.parametrize("opt", ["call", "put"])
def test_greeks_match_finite_differences(opt):
    S, K, T, r, sig, q = 105, 100, 0.75, 0.04, 0.22, 0.01
    g = greeks(S, K, T, r, sig, q, opt)
    h = 1e-3
    fd_delta = (bs_price(S + h, K, T, r, sig, q, opt) - bs_price(S - h, K, T, r, sig, q, opt)) / (2 * h)
    fd_gamma = (bs_price(S + h, K, T, r, sig, q, opt) - 2 * bs_price(S, K, T, r, sig, q, opt) + bs_price(S - h, K, T, r, sig, q, opt)) / h**2
    fd_vega = (bs_price(S, K, T, r, sig + 1e-4, q, opt) - bs_price(S, K, T, r, sig - 1e-4, q, opt)) / 2e-4 / 100
    fd_rho = (bs_price(S, K, T, r + 1e-5, sig, q, opt) - bs_price(S, K, T, r - 1e-5, sig, q, opt)) / 2e-5 / 100
    assert g["delta"] == pytest.approx(fd_delta, abs=1e-5)
    assert g["gamma"] == pytest.approx(fd_gamma, abs=1e-4)
    assert g["vega"] == pytest.approx(fd_vega, abs=1e-5)
    assert g["rho"] == pytest.approx(fd_rho, abs=1e-5)


def test_theta_matches_finite_difference_per_day():
    S, K, T, r, sig = 100, 100, 1.0, 0.05, 0.2
    h = 1 / 365
    fd = (bs_price(S, K, T - h, r, sig, 0, "call") - bs_price(S, K, T, r, sig, 0, "call")) / 1
    assert greeks(S, K, T, r, sig, 0, "call")["theta"] == pytest.approx(fd, abs=1e-3)


def test_degenerate_expiry_greeks_are_finite():
    g = greeks(120, 100, 0, 0.05, 0.2, 0, "call")
    assert g["delta"] == 1.0 and g["gamma"] == 0.0
    g = greeks(80, 100, 0, 0.05, 0.2, 0, "put")
    assert g["delta"] == -1.0


def test_historical_volatility_known_series():
    prices = pd.Series([100.0, 101.0, 100.0, 101.0, 100.0, 101.0])
    rets = log_returns(prices)
    expected = rets.std(ddof=1) * np.sqrt(252)
    assert historical_volatility(prices) == pytest.approx(expected)
    assert annualised_volatility(rets) == pytest.approx(expected)


def test_rolling_volatility_has_expected_warmup():
    prices = pd.Series(np.linspace(100, 120, 40))
    rv = rolling_volatility(prices, window=20)
    assert rv.iloc[:19].isna().all()  # first full 20-return window completes at position 19
    assert rv.iloc[19:].notna().all()
