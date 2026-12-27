"""The array engine must agree with the scalar engine, which stays the reference, at every point and edge case."""
import itertools
import warnings

import numpy as np
import pytest

from modules import black_scholes as bs
from modules import sensitivity as sens
from modules import vectorized as vec
from modules.greeks import greeks

SPOTS = (0.8, 60.0, 100.0, 25280.4)
RELATIVE_STRIKES = (0.6, 0.95, 1.0, 1.05, 1.7)
YEARS = (0.0, 1 / 365, 0.25, 3.0)
VOLS = (0.0, 0.05, 0.2, 1.5)
CARRY = ((0.065, 0.0), (0.0, 0.0), (-0.01, 0.02), (0.05, 0.08))
CASES = list(itertools.product(SPOTS, RELATIVE_STRIKES, YEARS, VOLS, CARRY, ("call", "put")))


def test_price_matches_the_scalar_engine_everywhere():
    for S, m, T, v, (r, q), side in CASES:
        assert float(vec.price(S, S * m, T, r, v, q, side)) == pytest.approx(bs.bs_price(S, S * m, T, r, v, q, side), rel=1e-11, abs=1e-11 * S), (S, m, T, v, r, q, side)


@pytest.mark.parametrize("name", vec.GREEK_NAMES)
def test_every_greek_matches_the_scalar_engine_everywhere(name):
    for S, m, T, v, (r, q), side in CASES:
        expected = greeks(S, S * m, T, r, v, q, side)[name]
        assert float(vec.greek(name, S, S * m, T, r, v, q, side)) == pytest.approx(expected, rel=1e-9, abs=1e-11), (S, m, T, v, r, q, side)


def test_inputs_broadcast_against_each_other():
    out = vec.price(np.array([90.0, 100.0, 110.0]), 100.0, np.array([[0.1], [1.0]]), 0.05, 0.2)
    assert out.shape == (2, 3)
    assert out[1, 2] == pytest.approx(bs.bs_price(110, 100, 1.0, 0.05, 0.2))


def test_expiry_and_live_points_can_share_one_grid_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = vec.price(105.0, 100.0, np.array([0.0, 0.5]), 0.05, np.array([[0.0], [0.2]]))
        vec.greeks(105.0, 100.0, np.array([0.0, 0.5]), 0.05, np.array([[0.0], [0.2]]))
    assert out[0, 0] == out[1, 0] == 5.0


@pytest.mark.parametrize("bad", [dict(S=-1.0), dict(S=0.0), dict(K=0.0), dict(T=-0.1), dict(sigma=-0.2), dict(S=np.nan), dict(r=np.inf), dict(option_type="straddle")])
def test_invalid_inputs_are_rejected_like_in_the_scalar_engine(bad):
    good = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.0, option_type="call")
    with pytest.raises(bs.InputError):
        vec.price(**(good | bad))
    with pytest.raises(bs.InputError):
        bs.bs_price(**(good | bad))


def test_one_bad_value_in_an_array_is_rejected():
    with pytest.raises(bs.InputError):
        vec.price(np.array([100.0, -5.0]), 100.0, 1.0, 0.05, 0.2)


def test_unknown_greek_is_rejected():
    with pytest.raises(bs.InputError):
        vec.greek("vanna", 100.0, 100.0, 1.0, 0.05, 0.2)


# --- Surface grids: [row, column] = [y, x] ------------------------------------------------------

X = np.array([80.0, 100.0, 125.0])
VOL = np.array([0.0, 0.2, 0.6, 0.9])


@pytest.mark.parametrize("side", ["call", "put"])
def test_price_grids_put_each_input_on_the_documented_axis(side):
    price_vol = sens.price_grid(100, 0.5, 0.05, 0.2, 0.01, side, X, VOL)
    strike_spot = sens.strike_price_grid(0.5, 0.05, 0.2, 0.01, side, X, X * 1.1)
    time_vol = sens.time_vol_grid(100, 105, 0.05, 0.01, side, np.array([0.0, 0.5, 1.0]), VOL)
    assert price_vol.shape == (4, 3) and strike_spot.shape == (3, 3) and time_vol.shape == (4, 3)
    for i, v in enumerate(VOL):
        for j, s in enumerate(X):
            assert price_vol[i, j] == pytest.approx(bs.bs_price(s, 100, 0.5, 0.05, v, 0.01, side), abs=1e-10)
        for j, t in enumerate((0.0, 0.5, 1.0)):
            assert time_vol[i, j] == pytest.approx(bs.bs_price(100, 105, t, 0.05, v, 0.01, side), abs=1e-10)
    for i, s in enumerate(X):
        for j, k in enumerate(X * 1.1):
            assert strike_spot[i, j] == pytest.approx(bs.bs_price(s, k, 0.5, 0.05, 0.2, 0.01, side), abs=1e-10)


@pytest.mark.parametrize("name", vec.GREEK_NAMES)
def test_greek_grids_match_the_scalar_greeks(name):
    by_vol = sens.greek_grid(name, 100, 0.5, 0.05, 0.2, 0.01, "put", X, VOL)
    by_time = sens.greek_time_grid(name, 100, 0.05, 0.2, 0.01, "put", X, np.array([0.1, 2.0]))
    for i, v in enumerate(VOL):
        for j, s in enumerate(X):
            assert by_vol[i, j] == pytest.approx(greeks(s, 100, 0.5, 0.05, v, 0.01, "put")[name], abs=1e-11)
    for i, t in enumerate((0.1, 2.0)):
        for j, s in enumerate(X):
            assert by_time[i, j] == pytest.approx(greeks(s, 100, t, 0.05, 0.2, 0.01, "put")[name], abs=1e-11)
