"""Sliders for the shared option parameters. Any page can show any subset, and all of them stay in step."""
from __future__ import annotations

from typing import Sequence

import streamlit as st

from components import state
from components.context import MarketContext
from components.metrics import price_digits

DAY_LIMIT, VOL_LIMIT = 730, 120.0


def _price_slider(market: MarketContext, name: str, label: str, key: str) -> None:
    value = state.store()[name]
    centre = market.model_price or state.store()["spot"]
    step = state.strike_step(centre)
    low, high = min(state.round_strike(centre * 0.5, step), value), max(state.round_strike(centre * 1.5, step), value)
    st.slider(label, low, high, step=step, format=f"%,.{price_digits(centre)}f", **state.bind(name, key))


def _slider(market: MarketContext, name: str, prefix: str) -> None:
    key, p = f"{prefix}_{name}", state.inputs(market)
    if name == "spot":
        _price_slider(market, name, "Underlying price", key)
    elif name == "strike":
        _price_slider(market, name, "Strike", key)
    elif name == "days":
        st.slider("Days to expiry", 0, max(DAY_LIMIT, p.days), step=1, **state.bind("days", key))
    elif name == "sigma_pct":
        value = p.sigma * 100
        st.slider("Volatility (%)", min(1.0, value), max(VOL_LIMIT, value), step=0.5, format="%.2f", **state.bind("sigma_pct", key, value))
    elif name == "rate":
        st.slider("Risk-free rate (%)", min(-2.0, p.r * 100), max(15.0, p.r * 100), step=0.25, format="%.2f", **state.bind("rate", key))
    elif name == "div":
        st.slider("Dividend yield (%)", 0.0, max(12.0, p.q * 100), step=0.25, format="%.2f", **state.bind("div", key))
    else:
        raise ValueError(f"Unknown parameter: {name}")


def option_sliders(market: MarketContext, prefix: str, names: Sequence[str], columns: int = 1) -> None:
    """Draw sliders for `names` in one column, or side by side."""
    if columns == 1:
        for name in names:
            _slider(market, name, prefix)
        return
    for column, name in zip(st.columns(columns, gap="medium"), names):
        with column:
            _slider(market, name, prefix)


def reset_to_market(market: MarketContext, key: str) -> None:
    """Undo manual changes: latest close, at-the-money strike, 90 days, historical volatility."""
    def reset() -> None:
        price = market.model_price
        if price is not None:
            state.use_market_price(price, market.snapshot.last_bar)
        state.set_params(strike=state.round_strike(state.store()["spot"]), days=state.DEFAULTS["days"], vol_source=state.DEFAULTS["vol_source"])

    st.button("Reset to market", key=key, type="tertiary", icon=":material/restart_alt:", on_click=reset,
              help="Latest close, at-the-money strike, 90 days and 60-day historical volatility.")
