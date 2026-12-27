"""Payoff Simulator: what an option position gains or loses at expiry, and what the model says before then."""
from __future__ import annotations

import html
import math
from functools import lru_cache
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st

from components import charts, layout, plot, state
from components.context import MarketContext
from components.controls import option_sliders
from components.metrics import card, fmt, fmt_price, number, price_digits, rail, sign_tone
from components.state import OptionInputs
from components.theme import CORAL, EMERALD, SLATE
from dashboards.option_pricing import price_format, spot_origin
from modules import black_scholes as bs
from modules import payoff as pay
from modules.greeks import greeks

MODEL, OWN = "Model price", "My own price"
CURVE_POINTS = 241


def render(market: MarketContext) -> None:
    layout.page_header("Payoff Simulator", "Build an option position and see its profit or loss across prices at expiry.")
    layout.instrument_strip(market)
    st.html(_tile_styles())
    _simulator(market)


# --- Strategy tiles --------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _tile_styles() -> str:
    """One small payoff drawing per strategy, computed with the same payoff functions as the chart."""
    prices = np.linspace(70, 130, 121)
    rules = []
    for template in pay.TEMPLATES.values():
        strikes = [100.0] if len(template.strikes) == 1 else [92.0, 108.0]
        legs = template.legs(100.0, strikes, lambda kind, k: bs.bs_price(100.0, k, 0.35, 0.0, 0.25, 0.0, kind))
        profit = pay.profit_at_expiry(legs, prices)
        scale = max(abs(profit).max(), 1e-9)
        x, y = (prices - 70) / 60 * 56 + 2, 15 - profit / scale * 11
        points = [f"{a:.1f},{b:.1f}" for a, b in zip(x, y)]
        up, down = [], []
        for i in range(len(points) - 1):
            (up if profit[i] + profit[i + 1] >= 0 else down).append(f"M{points[i]}L{points[i + 1]}")
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 60 30" fill="none" stroke-width="2.2" stroke-linecap="round">'
               f'<path d="M2 15H58" stroke="{SLATE}" stroke-opacity=".45" stroke-width="1"/>'
               f'<path d="{"".join(up)}" stroke="{EMERALD}"/><path d="{"".join(down)}" stroke="{CORAL}"/></svg>')
        rules.append(f'.st-key-pf_pick_{template.key} button::before{{background-image:url("data:image/svg+xml,{quote(svg)}")}}')
    return f"<style>{''.join(rules)}</style>"


def _pick(key: str) -> None:
    st.session_state.pf_strategy = key


def _strategies() -> pay.Template:
    st.session_state.setdefault("pf_strategy", "long_call")
    with st.container(key="pf_tiles"):
        for template in pay.TEMPLATES.values():
            active = template.key == st.session_state.pf_strategy
            st.button(template.name, key=f"pf_pick_{template.key}", type="primary" if active else "secondary", on_click=_pick, args=(template.key,), width="stretch")
    return pay.TEMPLATES[st.session_state.pf_strategy]


# --- Position ----------------------------------------------------------------------------------------------

def _two_strikes(market: MarketContext, p: OptionInputs) -> tuple[float, float]:
    """Spreads and strangles get their own pair of strikes, reset to 5% either side when the instrument changes."""
    anchor = (market.mode, market.instrument.symbol, p.spot_source == "placeholder")
    if st.session_state.get("pf_anchor") != anchor:
        step = state.strike_step(p.spot)
        st.session_state.pf_anchor = anchor
        st.session_state.pf_pair = (state.round_strike(p.spot * 0.95, step), state.round_strike(p.spot * 1.05, step))
    return st.session_state.pf_pair


def _set_pair(index: int, key: str) -> None:
    pair = list(st.session_state.pf_pair)
    pair[index] = st.session_state[key]
    st.session_state.pf_pair = tuple(pair)


def _strike_inputs(template: pay.Template, market: MarketContext, p: OptionInputs) -> list[float]:
    step, shape = state.strike_step(p.spot), price_format(p.spot)
    if len(template.strikes) == 1:
        st.number_input(template.strikes[0], min_value=0.0001, step=step, format=shape, **state.bind("strike", "pf_strike"))
        return [state.inputs(market).strike]
    pair = _two_strikes(market, p)
    for i, label in enumerate(template.strikes):
        key = f"pf_strike_{i}"
        st.session_state[key] = pair[i]
        st.number_input(label, min_value=0.0001, step=step, format=shape, key=key, on_change=_set_pair, args=(i, key))
    return list(pair)


def _premiums(market: MarketContext, template: pay.Template, strikes: list[float], p: OptionInputs) -> pay.PremiumFn:
    """Model premiums, or the user's own. Own premiums start from the model value, belong to one contract, and stay as typed."""
    def model(kind: str, strike: float) -> float:
        return bs.bs_price(p.spot, strike, p.T, p.r, p.sigma, p.q, kind)

    basis = st.segmented_control("Premiums", [MODEL, OWN], required=True, width="stretch", **state.keep("pf_basis", MODEL))
    if basis == MODEL:
        return model
    own: dict[tuple[str, float], float] = {}
    for leg in template.legs(p.spot, strikes, model):
        if leg.kind == "stock":
            continue
        own[(leg.kind, leg.strike)] = st.number_input(f"{leg.label()} at {fmt_price(leg.strike)}", min_value=0.0, step=state.strike_step(p.spot) / 10,
                                                      format=price_format(p.spot), **state.keep(f"pf_own_{market.instrument.symbol}_{template.key}_{leg.kind}_{leg.strike:g}",
                                                                                                round(leg.price, price_digits(p.spot))))
    return lambda kind, strike: own[(kind, strike)]


def payoff_table(legs: list[pay.Leg], prices: np.ndarray, p: OptionInputs, years_left: float, units: int) -> pd.DataFrame:
    return pd.DataFrame({"Underlying": prices, "Profit at expiry": pay.profit_at_expiry(legs, prices) * units,
                         f"Profit with {round(years_left * 365)} days left": pay.theoretical_profit(legs, prices, years_left, p.r, p.sigma, p.q) * units})


@st.fragment
def _simulator(market: MarketContext) -> None:
    state.refresh_if_needed()
    p = state.inputs(market)
    template = _strategies()
    left, right = st.columns([0.32, 0.68])
    with left, layout.panel("position"):
        layout.section(template.name, template.summary)
        st.html(f'<p class="q-view">Market view: <strong>{html.escape(template.view.lower())}</strong></p>')
        strikes = _strike_inputs(template, market, p)
        option_sliders(market, "pf", ("days", "sigma_pct"))
        p = state.inputs(market)
        premium = _premiums(market, template, strikes, p)
        units = st.number_input("Units of the underlying", min_value=1, max_value=1_000_000, step=1, **state.keep("pf_units", 1),
                                help="Multiplies every amount. Enter your broker's lot size to see a full contract.")
        passed = st.slider("Days from today", 0, max(p.days, 1), 0, key=f"pf_passed_{p.days}", disabled=p.days < 1,
                           help="Moves the model's profit line forward in time. The at-expiry line does not change.")
        span = st.slider("Price range around the current price", -90, 200, step=5, format="%d%%", **state.keep("pf_span", (-30, 30)))
        layout.footnote(f"Current price {fmt_price(p.spot)}. {spot_origin(market, p)}.")
    with right, layout.panel("payoff"):
        try:
            legs = template.legs(p.spot, strikes, premium)
        except bs.InputError as exc:
            st.error(f"{exc}.", icon=":material/error:")
            return
        low, high = span if span[0] < span[1] else (span[0], span[0] + 5)
        _results(market, p, template, legs, strikes, units, passed, low, high)


def _amount(value: float, digits: int, key: str, signed: bool = False) -> str:
    return "Unlimited" if math.isinf(value) else number(value, digits, key=key, signed=signed)


def _results(market: MarketContext, p: OptionInputs, template: pay.Template, legs: list[pay.Leg], strikes: list[float], units: int, passed: int, low: int, high: int) -> None:
    digits = price_digits(p.spot)
    net, (best, worst), roots = pay.net_premium(legs) * units, pay.profit_limits(legs), pay.break_evens(legs)
    flat = float(pay.profit_at_expiry(legs, p.spot)) * units
    roots_text = "<br>".join(number(root, digits, key=f"pf:be{i}") for i, root in enumerate(roots)) or "None"
    st.html(rail([
        card("Premium paid" if net >= 0 else "Premium received", number(abs(net), digits, key="pf:net"), "shares are bought at the current price" if any(leg.kind == "stock" for leg in legs) else
             "net of all option legs" if len(legs) > 1 else ""),
        card("Maximum profit", _amount(best * units, digits, "pf:best"), tone="pos"),
        card("Maximum loss", _amount(worst * units, digits, "pf:worst"), tone="neg"),
        card("Break-even" if len(roots) < 2 else "Break-evens", roots_text, "at expiry"),
        card("If the price stays put", number(flat, digits, key="pf:flat", signed=True), "profit or loss at expiry", sign_tone(flat)),
    ], minimum=118, extra_class="q-rail-flush"))

    prices = np.linspace(p.spot * (1 + low / 100), p.spot * (1 + high / 100), CURVE_POINTS)
    kinks = [k for k in (*strikes, *roots) if prices[0] < k < prices[-1]]
    prices = np.unique(np.concatenate([prices, kinks]))          # exact corners, however wide the range
    table = payoff_table(legs, prices, p, max(p.days - passed, 0) / 365, units)
    before = "Model value today" if passed == 0 else f"Model value in {passed} {'day' if passed == 1 else 'days'}"
    fig = charts.payoff_chart(prices, table.iloc[:, 1].to_numpy(), table.iloc[:, 2].to_numpy(), before, spot=p.spot, strikes=[k for k in strikes if prices[0] <= k <= prices[-1]],
                              break_evens=[b for b in roots if prices[0] <= b <= prices[-1]], revision=f"{market.instrument.symbol}-{template.key}-{low}-{high}")
    plot.show(fig, "pf_chart", title=f"{template.name}: profit and loss", subtitle=f"{market.instrument.name}, {p.summary}", source="Theoretical, before costs and tax", morph=False,
              filename=f"{market.file_stem}_{template.key}", alt=f"Profit and loss of a {template.name.lower()} at expiry. Maximum loss {fmt(worst * units)}, maximum profit {fmt(best * units)}.")
    _legs(legs, p, units, digits)
    plot.csv_button(table, f"{market.file_stem}_{template.key}_payoff.csv", key="pf_csv")
    layout.footnote("Profit at expiry is the value of every leg minus what it cost. Financing on the premium, commissions and tax are not included. This is an illustration, not a recommendation.")


def _legs(legs: list[pay.Leg], p: OptionInputs, units: int, digits: int) -> None:
    rows = []
    for leg in legs:
        delta = leg.quantity if leg.kind == "stock" else leg.quantity * greeks(p.spot, leg.strike, p.T, p.r, p.sigma, p.q, leg.kind)["delta"]
        cost = leg.quantity * leg.price * units
        rows.append(f"<tr><td>{leg.label()}</td><td>{fmt(leg.strike, digits) if leg.strike else ''}</td><td>{fmt(leg.price, digits)}</td>"
                    f"<td>{fmt(abs(cost), digits)} {'paid' if cost >= 0 else 'received'}</td><td>{fmt(delta * units, 2, signed=True)}</td></tr>")
    st.html('<div class="q-scroll"><table class="q-table"><caption class="q-hidden">Legs of the position</caption><thead><tr><th>Leg</th><th>Strike</th><th>Price</th><th>Amount</th><th>Delta</th></tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table></div>")
