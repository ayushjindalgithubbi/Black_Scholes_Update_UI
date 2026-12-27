"""The volatility measures added for the lab. Close-to-close volatility keeps its own tests."""
import numpy as np
import pandas as pd
import pytest

from modules import volatility as vol


def gbm(sigma, days=6000, steps=1, seed=1, per_year=252):
    """Daily open, high, low and close of a driftless geometric Brownian motion with a known volatility."""
    rng = np.random.default_rng(seed)
    moves = rng.standard_normal((days, steps)) * sigma / np.sqrt(per_year * steps)
    path = np.cumsum(moves, axis=1)
    start = np.concatenate([[0.0], np.cumsum(path[:-1, -1])])[:, None]
    path = np.hstack([start, start + path])
    idx = pd.bdate_range("2000-01-03", periods=days)
    return pd.DataFrame({"High": np.exp(path.max(1)), "Low": np.exp(path.min(1)), "Close": np.exp(path[:, -1])}, index=idx) * 100


def test_close_to_close_recovers_a_known_volatility():
    assert vol.historical_volatility(gbm(0.25)["Close"]) == pytest.approx(0.25, rel=0.03)


def test_parkinson_recovers_a_known_volatility():
    """With many steps a day the high-low estimator approaches the true value from below."""
    bars = gbm(0.25, days=4000, steps=400)
    estimate = vol.parkinson_volatility(bars["High"], bars["Low"])
    assert 0.235 < estimate < 0.252


def test_parkinson_matches_its_formula_and_ignores_bad_rows():
    high, low = pd.Series([102.0, 105.0, 99.0, np.nan]), pd.Series([100.0, 101.0, 101.0, 90.0])     # third row: high below low
    ratios = np.log([102 / 100, 105 / 101])
    assert vol.parkinson_volatility(high, low) == pytest.approx(np.sqrt((ratios**2).mean() / (4 * np.log(2)) * 252))
    assert np.isnan(vol.parkinson_volatility(high.head(1), low.head(1)))


def test_ewma_follows_its_recursion():
    close = gbm(0.3, days=300)["Close"]
    returns = vol.log_returns(close)
    variance = returns.iloc[0] ** 2
    for r in returns.iloc[1:]:
        variance = 0.94 * variance + 0.06 * r**2
    assert vol.ewma_volatility(close).iloc[-1] == pytest.approx(np.sqrt(variance * 252))


def test_ewma_reacts_to_a_shock_faster_than_a_long_window():
    close = gbm(0.1, days=400)["Close"].copy()
    close.iloc[-1] *= 1.08
    shocked, calm = vol.ewma_volatility(close), vol.ewma_volatility(close.iloc[:-1])
    window = vol.rolling_volatility(close, 252)
    assert shocked.iloc[-1] / calm.iloc[-1] > 2 * window.iloc[-1] / window.iloc[-2]


@pytest.mark.parametrize("lam", [0.0, 1.0, -0.5, 1.5])
def test_ewma_rejects_an_impossible_decay(lam):
    with pytest.raises(ValueError):
        vol.ewma_volatility(gbm(0.2, days=50)["Close"], lam)


def test_the_convention_stays_252_days_unless_asked():
    close = gbm(0.2, days=300)["Close"]
    factor = np.sqrt(365 / 252)
    assert vol.historical_volatility(close, 60, 365) == pytest.approx(vol.historical_volatility(close, 60) * factor)
    assert vol.rolling_volatility(close, 20, 365).iloc[-1] == pytest.approx(vol.rolling_volatility(close, 20).iloc[-1] * factor)
    assert vol.historical_volatility(close) == pytest.approx(vol.log_returns(close).std(ddof=1) * np.sqrt(252))


def test_cone_summarises_the_rolling_windows():
    close = gbm(0.2, days=700)["Close"]
    cone = vol.volatility_cone(close).set_index("window")
    assert list(cone.index) == list(vol.WINDOWS)
    ordered = cone[["min", "p25", "median", "p75", "max"]].to_numpy()
    assert (np.diff(ordered, axis=1) >= 0).all()
    for window in vol.WINDOWS:
        rolling = vol.rolling_volatility(close, window).dropna()
        assert cone.loc[window, "current"] == pytest.approx(rolling.iloc[-1])
        assert cone.loc[window, "max"] == pytest.approx(rolling.max())
        assert cone.loc[window, "observations"] == len(rolling)


def test_cone_leaves_out_windows_without_enough_history():
    cone = vol.volatility_cone(gbm(0.2, days=70)["Close"])
    assert list(cone["window"]) == [20, 30, 60]


def test_percentile_rank_counts_readings_at_or_below():
    readings = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan])
    assert vol.percentile_rank(readings, 3.0) == 75.0
    assert vol.percentile_rank(readings, 0.5) == 0.0
    assert np.isnan(vol.percentile_rank(pd.Series(dtype=float), 1.0))


def test_drawdown_measures_the_fall_from_the_running_peak():
    falls = vol.drawdown(pd.Series([100.0, 120.0, 90.0, 126.0, 113.4]))
    assert falls.tolist() == pytest.approx([0.0, 0.0, -0.25, 0.0, -0.10])
