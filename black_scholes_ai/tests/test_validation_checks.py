"""The self-checks on the pricing page must pass for a correct engine at any scale, and fail for a wrong one."""
import json

import numpy as np
import pytest

from modules import black_scholes as bs
from modules import validation


def test_no_false_alarm_across_a_wide_range_of_inputs():
    rng = np.random.default_rng(11)
    for _ in range(3000):
        S = 10 ** rng.uniform(-1, 5.5)
        inputs = (S, S * np.exp(rng.uniform(-0.9, 0.9)), rng.integers(1, 1825) / 365, rng.uniform(-0.03, 0.15), 10 ** rng.uniform(-2, 0.69), rng.uniform(0, 0.1))
        failed = [name for name, ok in validation.run_checks(*inputs).items() if ok is False]
        assert not failed, (failed, inputs)


@pytest.mark.parametrize("inputs", [
    (1.0834, 1.09, 90 / 365, 0.04, 0.07, 0.02),            # a currency pair: a one-cent bump is a big move here
    (90000.0, 95000.0, 30 / 365, 0.045, 0.5, 0.0),
    (25280.4, 25300.0, 90 / 365, 0.065, 0.1558, 0.0),
])
def test_ordinary_options_run_every_check(inputs):
    assert list(validation.run_checks(*inputs).values()) == [True] * 4


def test_volatility_is_not_solved_where_the_premium_ignores_it():
    """A call this deep in the money is worth the discounted difference at any volatility, so there is nothing to invert."""
    checks = validation.run_checks(25280.0, 15000.0, 30 / 365, 0.065, 0.15)
    assert checks["Implied vol round-trip"] is None and checks["Delta vs finite difference"] is True


@pytest.mark.parametrize("inputs", [(100.0, 100.0, 0.0, 0.05, 0.2), (100.0, 100.0, 1.0, 0.05, 0.0)])
def test_degenerate_inputs_leave_two_checks_out(inputs):
    checks = validation.run_checks(*inputs)
    assert checks["Implied vol round-trip"] is None and checks["Delta vs finite difference"] is None
    assert checks["Put-call parity"] is True


def test_a_wrong_engine_is_caught(monkeypatch):
    monkeypatch.setattr(validation, "bs_price", lambda S, K, T, r, sigma, q=0.0, kind="call": bs.bs_price(S * 1.01, K, T, r, sigma * 1.02, q, kind))
    checks = validation.run_checks(100.0, 100.0, 1.0, 0.05, 0.2)
    assert checks["Implied vol round-trip"] is False and checks["Delta vs finite difference"] is False


def test_results_are_plain_values():
    assert json.loads(json.dumps(validation.run_checks(100.0, 100.0, 1.0, 0.05, 0.2)))["Put-call parity"] is True
