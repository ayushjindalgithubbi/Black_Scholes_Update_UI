"""Strategy payoffs, checked against textbook closed forms, a dense grid, and an independent integral."""
import math

import numpy as np
import pytest
from scipy.integrate import quad

from modules import black_scholes as bs
from modules import payoff as pay
from modules.black_scholes import InputError

SPOT, LOW, HIGH = 100.0, 95.0, 110.0
CALL = {95.0: 9.0, 100.0: 6.0, 110.0: 2.5}
PUT = {95.0: 2.0, 100.0: 4.0, 110.0: 11.0}


def premium(kind, strike):
    return (CALL if kind == "call" else PUT)[strike]


def legs(key):
    template = pay.TEMPLATES[key]
    return template.legs(SPOT, [100.0] if len(template.strikes) == 1 else [LOW, HIGH], premium)


# key: (maximum profit, maximum loss, break-evens, net option premium), worked out by hand from the premiums above
BY_HAND = {
    "long_call": (math.inf, -6.0, [106.0], 6.0),
    "long_put": (96.0, -4.0, [96.0], 4.0),
    "short_call": (6.0, -math.inf, [106.0], -6.0),
    "short_put": (4.0, -96.0, [96.0], -4.0),
    "covered_call": (6.0, -94.0, [94.0], -6.0),            # shares at 100, less the 6 received
    "protective_put": (math.inf, -4.0, [104.0], 4.0),
    "bull_call_spread": (15.0 - 6.5, -6.5, [101.5], 6.5),   # width 15, cost 9 - 2.5
    "bear_put_spread": (15.0 - 9.0, -9.0, [101.0], 9.0),    # width 15, cost 11 - 2
    "long_straddle": (math.inf, -10.0, [90.0, 110.0], 10.0),
    "long_strangle": (math.inf, -4.5, [90.5, 114.5], 4.5),
}


def test_every_requested_strategy_is_available():
    assert set(BY_HAND) == set(pay.TEMPLATES)


@pytest.mark.parametrize("key", BY_HAND)
def test_limits_break_evens_and_premium_match_the_hand_calculation(key):
    best, worst, roots, net = BY_HAND[key]
    position = legs(key)
    assert pay.profit_limits(position) == (pytest.approx(best), pytest.approx(worst))
    assert pay.break_evens(position) == pytest.approx(roots)
    assert pay.net_premium(position) == pytest.approx(net)


@pytest.mark.parametrize("key", BY_HAND)
def test_limits_and_break_evens_agree_with_a_dense_grid(key):
    position = legs(key)
    prices = np.linspace(0.0, 400.0, 400_001)
    profit = pay.profit_at_expiry(position, prices)
    best, worst = pay.profit_limits(position)
    if math.isfinite(best):
        assert profit.max() == pytest.approx(best)
    else:
        assert profit[-1] == profit.max() > 200
    if math.isfinite(worst):
        assert profit.min() == pytest.approx(worst)
    else:
        assert profit[-1] == profit.min() < -200
    crossings = prices[1:][np.sign(profit[1:]) != np.sign(profit[:-1])]
    for root in pay.break_evens(position):
        assert float(pay.profit_at_expiry(position, root)) == pytest.approx(0.0, abs=1e-9)
        assert np.abs(crossings - root).min() < 0.01


def test_calls_and_puts_pay_the_textbook_amounts():
    prices = np.array([80.0, 100.0, 130.0])
    assert pay.Leg("call", 1, 6.0, 100.0).value_at_expiry(prices) == pytest.approx([0, 0, 30])
    assert pay.Leg("put", 1, 4.0, 100.0).value_at_expiry(prices) == pytest.approx([20, 0, 0])
    assert pay.profit_at_expiry(legs("long_call"), prices) == pytest.approx([-6, -6, 24])
    assert pay.profit_at_expiry(legs("covered_call"), prices) == pytest.approx([-14, 6, 6])


def test_a_short_position_mirrors_the_long_one():
    prices = np.linspace(0, 300, 61)
    for kind in ("call", "put"):
        assert pay.profit_at_expiry(legs(f"short_{kind}"), prices) == pytest.approx(-pay.profit_at_expiry(legs(f"long_{kind}"), prices))


def test_covered_call_has_the_shape_of_a_short_put():
    """Put-call parity at expiry: shares minus a call equals cash minus a put, so the two lines differ by a constant."""
    prices = np.linspace(0, 300, 61)
    gap = pay.profit_at_expiry(legs("covered_call"), prices) - pay.profit_at_expiry(legs("short_put"), prices)
    assert np.ptp(gap) == pytest.approx(0.0, abs=1e-9)


def test_straddle_is_a_long_call_plus_a_long_put():
    prices = np.linspace(0, 300, 61)
    both = pay.profit_at_expiry(legs("long_call"), prices) + pay.profit_at_expiry(legs("long_put"), prices)
    assert pay.profit_at_expiry(legs("long_straddle"), prices) == pytest.approx(both)


@pytest.mark.parametrize("key", BY_HAND)
def test_discounted_expected_payoff_equals_the_black_scholes_cost(key):
    """Independent of every formula in the engine: integrate the payoff over the lognormal price distribution. At model
    premiums a position is worth exactly what it costs, so the discounted expectation must equal the money paid."""
    S, T, r, q, v = 100.0, 0.7, 0.05, 0.02, 0.3
    template = pay.TEMPLATES[key]
    strikes = [100.0] if len(template.strikes) == 1 else [LOW, HIGH]
    position = template.legs(S, strikes, lambda kind, k: bs.bs_price(S, k, T, r, v, q, kind))
    drift, spread = (r - q - v * v / 2) * T, v * math.sqrt(T)

    def integrand(z):
        terminal = S * math.exp(drift + spread * z)
        return float(pay.payoff_at_expiry(position, terminal)) * math.exp(-z * z / 2) / math.sqrt(2 * math.pi)

    kinks = [(math.log(k / S) - drift) / spread for k in strikes]
    expected = quad(integrand, -10, 10, points=kinks, limit=200)[0] * math.exp(-r * T)
    # Holding a share means giving up its dividends, so a stock leg is worth S * exp(-qT), not S.
    shares = sum(leg.quantity for leg in position if leg.kind == "stock")
    assert expected == pytest.approx(pay.net_premium(position) + shares * S * math.exp(-q * T), abs=1e-6)


@pytest.mark.parametrize("key", BY_HAND)
def test_model_profit_runs_into_profit_at_expiry(key):
    prices = np.linspace(40, 200, 33)
    position = legs(key)
    assert pay.theoretical_profit(position, prices, 0.0, 0.05, 0.3, 0.01) == pytest.approx(pay.profit_at_expiry(position, prices))


def test_model_profit_is_zero_when_nothing_has_changed():
    S, T, r, v = 100.0, 0.5, 0.05, 0.25
    for template in pay.TEMPLATES.values():
        strikes = [100.0] if len(template.strikes) == 1 else [LOW, HIGH]
        position = template.legs(S, strikes, lambda kind, k: bs.bs_price(S, k, T, r, v, 0.0, kind))
        assert float(pay.theoretical_profit(position, S, T, r, v)) == pytest.approx(0.0, abs=1e-9)


def test_random_spreads_keep_profit_between_the_limits():
    rng = np.random.default_rng(3)
    for _ in range(200):
        S, (k1, k2) = rng.uniform(5, 5000), sorted(rng.uniform(0.7, 1.3, 2))
        T, v = rng.uniform(0.02, 2), rng.uniform(0.05, 1.0)
        for key in ("bull_call_spread", "bear_put_spread", "long_strangle"):
            position = pay.TEMPLATES[key].legs(S, [S * k1, S * k2], lambda kind, k: bs.bs_price(S, k, T, 0.05, v, 0.0, kind))
            best, worst = pay.profit_limits(position)
            profit = pay.profit_at_expiry(position, rng.uniform(0, 3 * S, 400))
            assert profit.max() <= best + 1e-6 and profit.min() >= worst - 1e-6
            for root in pay.break_evens(position):
                assert float(pay.profit_at_expiry(position, root)) == pytest.approx(0.0, abs=1e-6 * S)


# --- Positions that cannot exist ------------------------------------------------------------------

def test_strikes_must_be_in_order():
    for key in ("bull_call_spread", "bear_put_spread", "long_strangle"):
        for strikes in ([HIGH, LOW], [LOW, LOW]):
            with pytest.raises(InputError, match="lower strike"):
                pay.TEMPLATES[key].legs(SPOT, strikes, premium)


def test_wrong_number_of_strikes_is_rejected():
    with pytest.raises(InputError):
        pay.TEMPLATES["long_call"].legs(SPOT, [95.0, 110.0], premium)


@pytest.mark.parametrize("bad", [dict(kind="future"), dict(strike=None), dict(strike=-1.0), dict(price=-1.0), dict(price=float("nan")), dict(quantity=0)])
def test_invalid_legs_are_rejected(bad):
    with pytest.raises(InputError):
        pay.Leg(**(dict(kind="call", quantity=1, price=5.0, strike=100.0) | bad))


def test_a_free_option_has_no_break_even_below_its_strike():
    position = [pay.Leg("call", 1, 0.0, 100.0)]
    assert pay.break_evens(position) == [100.0]
    assert pay.profit_limits(position) == (math.inf, 0.0)
