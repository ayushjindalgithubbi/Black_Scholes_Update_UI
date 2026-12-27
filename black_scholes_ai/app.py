"""Entry point: streamlit run app.py

Two explicit data modes:
  ONLINE  - Yahoo Finance via yfinance (delayed / historical daily bars).
  DEMO    - Simulated prices, labelled SIMULATED everywhere. Makes no Yahoo calls.

Each run: the sidebar picks a page and an instrument, prices load once, the shared option parameters follow the
instrument, and the chosen dashboard draws itself. Everything below that point reruns in fragments.
"""
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from components import context, layout, sidebar, state
from components.layout import inject_css
from dashboards import analytics_ai, greeks_lab, market_overview, option_pricing, payoff_simulator
from modules import market_data as md

load_dotenv()
st.set_page_config(page_title="Black–Scholes Quant Platform", page_icon=str(Path(__file__).parent / "assets" / "icon.svg"), layout="wide",
                   initial_sidebar_state=sidebar.WIDTH)
inject_css()

DASHBOARDS = {
    sidebar.OVERVIEW: market_overview.render,
    sidebar.PRICING: option_pricing.render,
    sidebar.PAYOFF: payoff_simulator.render,
    sidebar.GREEKS: greeks_lab.render,
    sidebar.ANALYTICS: analytics_ai.render,
}


def switch_to_demo() -> None:
    st.session_state.data_mode = context.DEMO


def data_notices(market: context.MarketContext) -> None:
    """Say plainly when prices are missing or simulated, and offer the way forward."""
    if not market.online:
        with st.container(key="demo_banner"):
            st.info("Offline demo mode: every price, chart and metric is SIMULATED. No Yahoo Finance data is used.", icon=":material/science:")
    elif market.error is not None:
        last = f" Last successful retrieval this session: {market.last_success}." if market.last_success else ""
        st.warning(f"**Market data unavailable for {market.instrument.symbol}.** {md.hint(market.error.kind)}{last} "
                   "The pricing pages still work with a price you enter yourself.", icon=":material/cloud_off:")
        with st.container(key="data_actions", horizontal=True, vertical_alignment="center"):
            st.button("Try again", key="data_retry", icon=":material/refresh:", on_click=context.forget_failures)
            st.button("Use the offline demo", key="data_demo", icon=":material/science:", on_click=switch_to_demo)
            layout.footnote(f"Detail: {market.error}")


choices, instrument_slot = sidebar.render()
with st.spinner(f"Loading {choices.instrument.name}"):
    market = context.load(choices.mode, choices.instrument, choices.start, choices.end)
state.follow_market(market)
sidebar.instrument_card(instrument_slot, market)
data_notices(market)
DASHBOARDS[choices.page](market)
layout.enable_motion()
