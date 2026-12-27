import math

import pytest

from modules.black_scholes import (
    InputError, bs_price, implied_volatility, intrinsic_value, moneyness,
    put_call_parity_residual, break_even,
)


# Reference values: Hull, Options, Futures and Other Derivatives (S=K=100, T=1, r=5%, sigma=20%, q=0)
def test_atm_reference_call_and_put():
    assert bs_price(100, 100, 1, 0.05, 0.2, 0, "call") == pytest.approx(10.4506, abs=1e-4)
    assert bs_price(100, 100, 1, 0.05, 0.2, 0, "put") == pytest.approx(5.5735, abs=1e-4)


def test_itm_and_otm_ordering():
    itm = bs_price(110, 100, 0.5, 0.03, 0.25, 0, "call")
    atm = bs_price(100, 100, 0.5, 0.03, 0.25, 0, "call")
    otm = bs_price(90, 100, 0.5, 0.03, 0.25, 0, "call")
    assert itm > atm > otm > 0
    assert moneyness(110, 100, "call") == "ITM"
    assert moneyness(90, 100, "call") == "OTM"
    assert moneyness(100, 100, "call") == "ATM"


@pytest.mark.parametrize("S,K,T,r,sig,q", [
    (100, 100, 1, 0.05, 0.2, 0.0),
    (95, 105, 0.25, 0.07, 0.35, 0.02),
    (250, 200, 2.0, 0.04, 0.15, 0.01),
])
def test_put_call_parity(S, K, T, r, sig, q):
    assert abs(put_call_parity_residual(S, K, T, r, sig, q)) < 1e-9


def test_zero_expiry_returns_intrinsic():
    assert bs_price(120, 100, 0, 0.05, 0.2, 0, "call") == 20
    assert bs_price(120, 100, 0, 0.05, 0.2, 0, "put") == 0
    assert bs_price(80, 100, 0, 0.05, 0.2, 0, "put") == 20


def test_zero_volatility_uses_forward_intrinsic():
    # With zero vol, the price collapses to discounted forward intrinsic value.
    expected = max(100 - 90 * math.exp(-0.05 * 1), 0)
    assert bs_price(100, 90, 1, 0.05, 0.0, 0, "call") == pytest.approx(expected)


def test_prices_are_monotone_in_volatility_and_spot():
    vols = [0.1, 0.2, 0.3, 0.4]
    prices = [bs_price(100, 100, 1, 0.05, v, 0, "call") for v in vols]
    assert prices == sorted(prices)
    spots = [80, 90, 100, 110]
    prices = [bs_price(s, 100, 1, 0.05, 0.2, 0, "call") for s in spots]
    assert prices == sorted(prices)


@pytest.mark.parametrize("bad", [
    dict(S=0, K=100, T=1, r=0.05, sigma=0.2),
    dict(S=100, K=-1, T=1, r=0.05, sigma=0.2),
    dict(S=100, K=100, T=-1, r=0.05, sigma=0.2),
    dict(S=100, K=100, T=1, r=0.05, sigma=-0.2),
    dict(S=float("nan"), K=100, T=1, r=0.05, sigma=0.2),
])
def test_invalid_inputs_raise(bad):
    with pytest.raises(InputError):
        bs_price(option_type="call", q=0.0, **bad)


def test_invalid_option_type_raises():
    with pytest.raises(InputError):
        bs_price(100, 100, 1, 0.05, 0.2, 0, "straddle")


def test_implied_volatility_round_trip():
    for sigma in (0.1, 0.25, 0.6):
        for opt in ("call", "put"):
            price = bs_price(100, 105, 0.5, 0.06, sigma, 0.01, opt)
            iv = implied_volatility(price, 100, 105, 0.5, 0.06, 0.01, opt)
            assert iv == pytest.approx(sigma, abs=1e-5)


def test_implied_volatility_rejects_arbitrage_prices():
    # Call priced above the spot is impossible.
    assert implied_volatility(150, 100, 100, 1, 0.05, 0, "call") is None
    assert implied_volatility(0, 100, 100, 1, 0.05, 0, "call") is None


def test_intrinsic_and_break_even():
    assert intrinsic_value(100, 90, "call") == 10
    assert intrinsic_value(100, 90, "put") == 0
    assert break_even(100, 5, "call") == 105
    assert break_even(100, 5, "put") == 95
