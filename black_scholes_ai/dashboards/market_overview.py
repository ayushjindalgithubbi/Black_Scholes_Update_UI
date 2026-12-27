"""Market Overview: what the selected instrument has done, and how much it moves."""
from __future__ import annotations

import html
from datetime import timedelta

import pandas as pd
import streamlit as st

from components import charts, layout, plot, state
from components.context import MarketContext
from components.metrics import card, fmt, fmt_price, number, rail, sign_tone
from modules.volatility import annualised_return, annualised_volatility, drawdown, log_returns, rolling_volatility

SHORT_PERIOD_BARS = 126      # below half a trading year an annualised return is mostly extrapolation
ROLLING_WINDOWS = [20, 30, 60, 90, 252]


def render(market: MarketContext) -> None:
    layout.page_header("Market Overview", "Price, returns and volatility for the selected instrument.")
    layout.instrument_strip(market)
    if not market.has_prices:
        layout.empty_state("No price history is loaded", "Pick another instrument, retry, or switch to the offline demo in the sidebar. "
                           "The pricing pages still work with a price you enter yourself.")
        return
    _statistics(market)
    _price(market)
    left, right = st.columns(2)
    with left:
        _returns(market)
    with right:
        _rolling(market)
    _performance(market)
    _table(market)


def _revision(market: MarketContext) -> str:
    """Zoom is kept until the instrument or the period changes."""
    return f"{market.mode}-{market.instrument.symbol}-{market.history.index[0]:%Y%m%d}-{market.history.index[-1]:%Y%m%d}"


def _span(market: MarketContext) -> str:
    return f"{market.history.index[0]:%d %b %Y} to {market.history.index[-1]:%d %b %Y}"


def _range_cell(low: float, high: float, last: float) -> str:
    position = 50.0 if high <= low else (last - low) / (high - low) * 100
    return ('<div class="q-stat"><div class="q-stat-label">52-week range</div>'
            f'<div class="q-range" role="img" aria-label="Last close is {position:.0f}% of the way from the 52-week low to the high">'
            f'<i style="left:{min(max(position, 0), 100):.1f}%"></i></div>'
            f'<div class="q-range-ends"><span>{html.escape(fmt_price(low))}</span><span>{html.escape(fmt_price(high))}</span></div></div>')


def _statistics(market: MarketContext) -> None:
    close, snap, days = market.history["Close"], market.snapshot, market.instrument.periods_per_year
    change = close.iloc[-1] / close.iloc[0] - 1
    vol = annualised_volatility(log_returns(close), days) * 100
    growth = annualised_return(close, days) * 100
    year = market.full_history.loc[market.full_history.index > market.full_history.index[-1] - timedelta(days=365)]
    growth_note = f"extrapolated from {len(close)} days" if len(close) < SHORT_PERIOD_BARS else "compound growth rate"
    volume = (number(snap.avg_volume, 0, key="mo:volume") if snap.avg_volume else "n/a")
    st.html(rail([
        card("Period return", number(change * 100, 2, key="mo:return", suffix="%", signed=True), _span(market), sign_tone(change)),
        card("Annualised return", number(growth, 2, key="mo:growth", suffix="%", signed=True), growth_note, sign_tone(growth)),
        card("Historical volatility", number(vol, 2, key="mo:vol", suffix="%"), f"annualised on {days} days"),
        _range_cell(float(year["Low"].min()), float(year["High"].max()), float(close.iloc[-1])),
        card("Average volume", volume, "last 30 days" if snap.avg_volume else "not reported for this instrument"),
    ], minimum=165))


@st.fragment
def _price(market: MarketContext) -> None:
    has_volume = bool(market.history["Volume"].sum() > 0)
    with layout.panel("price"):
        layout.section("Price", "Drag across the chart to zoom in, double-click to reset.", "Tap the chart to read values. Open it full screen to zoom.")
        with layout.toolbar("price"):
            kind = st.segmented_control("Chart type", ["Line", "Candles"], required=True, **state.keep("mo_kind", "Line"))
            averages = st.pills("Moving averages", [20, 50, 200], selection_mode="multi", format_func=lambda w: f"{w} days", **state.keep("mo_ma", [50, 200]))
            show_volume = st.toggle("Volume", disabled=not has_volume, **state.keep("mo_volume", True))
        fig = charts.price_chart(market.full_history, market.history, candles=kind == "Candles", averages=averages or [],
                                 volume=show_volume and has_volume, currency=market.currency, revision=_revision(market))
        plot.show(fig, "mo_price_chart", title="Price", subtitle=market.instrument.name, source=market.source_note, morph=False,
                  filename=f"{market.file_stem}_price", alt=f"Daily prices of {market.instrument.name}, {_span(market)}, last close {fmt_price(market.snapshot.latest_price)}.")


def _returns(market: MarketContext) -> None:
    returns = log_returns(market.history["Close"])
    with layout.panel("returns"):
        layout.section("Daily returns", "Black–Scholes assumes the gold curve. Real returns usually have a taller peak and fatter tails.")
        if len(returns) < 10:
            layout.notice("Too few days for a distribution. Choose a longer period.", "caution")
            return
        plot.show(charts.return_distribution(returns, _revision(market)), "mo_returns_chart", title="Distribution of daily returns", morph=False,
                  subtitle=market.instrument.name, source=market.source_note, filename=f"{market.file_stem}_returns",
                  alt=f"Histogram of {len(returns)} daily log returns with a normal curve of the same mean and standard deviation.")
        st.html(rail([
            card("Best day", fmt(returns.max() * 100, suffix="%", signed=True), f"{returns.idxmax():%d %b %Y}"),
            card("Worst day", fmt(returns.min() * 100, suffix="%"), f"{returns.idxmin():%d %b %Y}"),
            card("Skew", fmt(returns.skew()), "below 0: larger falls"),
            card("Excess kurtosis", fmt(returns.kurt()), "above 0: fatter tails"),
        ], minimum=110, extra_class="q-rail-small"))


@st.fragment
def _rolling(market: MarketContext) -> None:
    with layout.panel("rolling"):
        layout.section("Rolling volatility", "Annualised volatility of daily log returns over a moving window.")
        window = st.segmented_control("Window", ROLLING_WINDOWS, required=True, format_func=lambda w: f"{w} days", **state.keep("mo_window", 20))
        series = rolling_volatility(market.full_history["Close"], window, market.instrument.periods_per_year).reindex(market.history.index)
        if series.notna().sum() < 2:
            layout.notice(f"Not enough history for a {window}-day window. Pick a shorter one.", "caution")
            return
        plot.show(charts.volatility_lines({window: series}, _revision(market), height=390), "mo_rolling_chart", title=f"{window}-day rolling volatility",
                  subtitle=market.instrument.name, source=market.source_note, morph=False, filename=f"{market.file_stem}_rolling_volatility",
                  alt=f"{window}-day rolling annualised volatility, now {fmt(series.dropna().iloc[-1] * 100)}%.")


def _performance(market: MarketContext) -> None:
    close = market.history["Close"]
    falls = drawdown(close)
    with layout.panel("performance"):
        layout.section("Performance and drawdown", f"Deepest fall in this period: {fmt(falls.min() * 100)}%, reached on {falls.idxmin():%d %b %Y}.")
        plot.show(charts.performance(close, falls, _revision(market)), "mo_performance_chart", title="Performance and drawdown", morph=False,
                  subtitle=market.instrument.name, source=market.source_note, filename=f"{market.file_stem}_performance",
                  alt=f"Growth of 100 over the period, ending at {fmt(close.iloc[-1] / close.iloc[0] * 100)}, and distance below the running peak.")


def price_table(market: MarketContext) -> pd.DataFrame:
    """Visible prices, newest first, with their provenance in every row."""
    table = market.history.iloc[::-1].reset_index()
    table["Date"] = table["Date"].dt.strftime("%Y-%m-%d")
    table["Source"] = market.source_note
    return table


def _table(market: MarketContext) -> None:
    with st.expander("Price data", icon=":material/table_rows:"):
        table = price_table(market)
        prices = st.column_config.NumberColumn(format="%,.2f" if market.snapshot.latest_price >= 10 else "%,.4f")
        st.dataframe(table.drop(columns="Source"), hide_index=True, height=320,
                     column_config={**dict.fromkeys(("Open", "High", "Low", "Close"), prices), "Volume": st.column_config.NumberColumn(format="%,d")})
        plot.csv_button(table, f"{market.file_stem}_prices.csv", key="mo_csv")
