"""Option parameters shared by every dashboard.

There is one store per session. A widget for, say, the strike may exist on several pages under different keys. Each run
seeds the widget from the store, and the widget's callback writes back to it. That keeps all pages in step without
rerunning the whole app for every slider move. Option type, rate and dividend yield are also shown in the sidebar, which
sits outside the dashboards' fragments, so changing one of those from a dashboard asks for one full run.

When the instrument changes, the underlying price follows the new instrument and the strike keeps its distance from it,
so a 5% out-of-the-money strike stays 5% out of the money. Expiry, volatility source, rates and option type carry over.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import streamlit as st

from components.context import MarketContext
from modules import black_scholes as bs
from modules.volatility import historical_volatility, log_returns

STORE = "option_params"
SIDEBAR_PARAMS = {"option_type", "rate", "div"}
SIDEBAR_PREFIX = "sb_"
REFRESH = "refresh_app"
KEPT = "kept_settings"
PLACEHOLDER_PRICE = 100.0
VOL_SOURCES: dict[str, tuple[str, int | None]] = {
    "hist60": ("Historical, last 60 days", 60),
    "hist252": ("Historical, last 252 days", 252),
    "manual": ("Manual", None),
}
DEFAULTS: dict[str, Any] = {
    "spot": PLACEHOLDER_PRICE, "strike": PLACEHOLDER_PRICE, "days": 90, "vol_source": "hist60", "manual_vol": 25.0,
    "rate": 6.5, "div": 0.0, "option_type": "call",
    "spot_source": "placeholder",      # "market", "manual" or "placeholder"
    "spot_date": None,                 # date of the close the price came from
    "anchor": None,                    # (mode, symbol) the current price belongs to
}


@dataclass(frozen=True)
class OptionInputs:
    """Validated-shape inputs for the engine. Rates and volatility are decimals, T is in years."""
    spot: float
    strike: float
    days: int
    sigma: float
    r: float
    q: float
    option_type: str
    spot_source: str
    spot_date: str | None
    vol_source: str
    vol_note: str

    @property
    def T(self) -> float:
        return self.days / 365.0

    @property
    def expiry(self) -> date:
        return date.today() + timedelta(days=self.days)

    @property
    def summary(self) -> str:
        return (f"S {self.spot:,.2f}, K {self.strike:,.2f}, {self.days} days, \u03c3 {self.sigma * 100:.2f}%, "
                f"r {self.r * 100:.2f}%, q {self.q * 100:.2f}%, {self.option_type}")

    def price(self, option_type: str | None = None) -> float:
        return bs.bs_price(self.spot, self.strike, self.T, self.r, self.sigma, self.q, option_type or self.option_type)


def store() -> dict[str, Any]:
    if STORE not in st.session_state:
        st.session_state[STORE] = dict(DEFAULTS)
    return st.session_state[STORE]


# --- Following the market -------------------------------------------------------------------------

def strike_step(price: float) -> float:
    """A round strike increment for this price level: 1, 2 or 5 times a power of ten, close to 0.4% of the price."""
    target = max(price, 1e-9) * 0.004
    power = 10.0 ** math.floor(math.log10(target))
    return min((m * power for m in (1.0, 2.0, 5.0, 10.0)), key=lambda step: abs(math.log(step / target)))


def round_strike(value: float, step: float | None = None) -> float:
    step = step or strike_step(value)
    decimals = max(0, -math.floor(math.log10(step)))
    return max(round(round(value / step) * step, decimals), round(step, decimals))


def follow_market(market: MarketContext) -> None:
    """Bring the stored price in line with the selected instrument. Runs once per full app run."""
    s = store()
    anchor, price = (market.mode, market.instrument.symbol), market.model_price
    if anchor != s["anchor"] or (s["spot_source"] == "placeholder" and price is not None):
        distance = s["strike"] / s["spot"]
        s["spot"] = float(price) if price is not None else PLACEHOLDER_PRICE
        s["strike"] = round_strike(s["spot"] * distance)
        s["spot_source"] = "market" if price is not None else "placeholder"
        s["anchor"] = anchor
    elif s["spot_source"] == "market" and price is not None:
        s["spot"] = float(price)
    if s["spot_source"] == "market" and price is not None:
        s["spot_date"] = market.snapshot.last_bar


def use_market_price(price: float, bar: str | None) -> None:
    s = store()
    s.update(spot=float(price), spot_source="market", spot_date=bar)


# --- Reading ----------------------------------------------------------------------------------------

def volatility(market: MarketContext) -> tuple[float, str]:
    """(sigma as a decimal, where it came from). The note states how many returns were really available."""
    s = store()
    label, window = VOL_SOURCES[s["vol_source"]]
    if window is None:
        return s["manual_vol"] / 100.0, "Entered manually"
    if market.full_history is not None and market.instrument.priceable:
        returns = len(log_returns(market.full_history["Close"]))
        sigma = historical_volatility(market.full_history["Close"], window, market.instrument.periods_per_year)
        if sigma == sigma:
            used = min(window, returns)
            detail = f"Last {used} daily returns" + (f" (fewer than the {window} asked for)" if used < window else "")
            return sigma, f"{detail}, annualised on {market.instrument.periods_per_year} days"
        reason = "Too little price history"
    elif market.has_prices:
        reason = "This instrument's prices do not feed the model"
    else:
        reason = "No price history is loaded"
    return s["manual_vol"] / 100.0, f"{reason}, so the manual value is used"


def inputs(market: MarketContext) -> OptionInputs:
    s = store()
    sigma, note = volatility(market)
    return OptionInputs(spot=s["spot"], strike=s["strike"], days=int(s["days"]), sigma=sigma, r=s["rate"] / 100.0,
                        q=s["div"] / 100.0, option_type=s["option_type"], spot_source=s["spot_source"], spot_date=s["spot_date"],
                        vol_source=s["vol_source"], vol_note=note)


# --- Widgets ----------------------------------------------------------------------------------------

def _commit(name: str, key: str) -> None:
    value, s = st.session_state[key], store()
    if value is None:
        return
    if name in SIDEBAR_PARAMS and not key.startswith(SIDEBAR_PREFIX):
        st.session_state[REFRESH] = True
    if name == "expiry":
        s["days"] = max((value - date.today()).days, 0)
    elif name == "sigma_pct":
        s["manual_vol"], s["vol_source"] = float(value), "manual"
    else:
        s[name] = value
        if name == "spot":
            s["spot_source"], s["spot_date"] = "manual", None


def bind(name: str, key: str, value: Any = None) -> dict[str, Any]:
    """Keyword arguments that tie a widget to a stored parameter. `value` overrides the seed for derived parameters
    such as "expiry" and "sigma_pct"."""
    st.session_state[key] = store()[name] if value is None else value
    return {"key": key, "on_change": _commit, "args": (name, key)}


def _remember(key: str) -> None:
    st.session_state.setdefault(KEPT, {})[key] = st.session_state[key]


def keep(key: str, default: Any) -> dict[str, Any]:
    """Keyword arguments for a setting that belongs to one page, such as a chart option. Streamlit forgets widgets a run
    does not draw, so without this every visit to another page would reset them."""
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get(KEPT, {}).get(key, default)
    return {"key": key, "on_change": _remember, "args": (key,)}


def set_params(**values: Any) -> None:
    """Change parameters from a button callback."""
    store().update(values)
    if SIDEBAR_PARAMS & values.keys():
        st.session_state[REFRESH] = True


def refresh_if_needed() -> None:
    """First line of every dashboard fragment: rerun the whole app when a parameter shown in the sidebar has changed."""
    if st.session_state.pop(REFRESH, False):
        st.rerun()
