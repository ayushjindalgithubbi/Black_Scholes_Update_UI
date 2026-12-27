"""Greeks & Volatility Lab: how the premium reacts to each input, and where the volatility input comes from."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from components import charts, layout, plot, state
from components.charts_3d import Axis, surface
from components.context import MarketContext
from components.controls import option_sliders
from components.metrics import card, fmt, number, rail
from components.state import OptionInputs
from modules import sensitivity as sens
from modules import vectorized as vec
from modules.greeks import GREEK_INFO, explain, format_greek, greeks
from modules.volatility import (WINDOWS, ewma_volatility, historical_volatility, log_returns, parkinson_volatility, percentile_rank,
                                rolling_volatility, volatility_cone)

EXPLORER, VOLATILITY = "Greeks explorer", "Volatility analysis"
AGAINST = {"spot": "Underlying price", "sigma": "Volatility", "days": "Time to expiry", "rate": "Interest rate"}
LINES_DEFAULT = [20, 60, 252]


def render(market: MarketContext) -> None:
    layout.page_header("Greeks & Volatility Lab", "How the premium reacts to each input, and what recent prices say about volatility.")
    layout.instrument_strip(market)
    _lab(market)


@st.fragment
def _lab(market: MarketContext) -> None:
    state.refresh_if_needed()
    view = st.segmented_control("View", [EXPLORER, VOLATILITY], required=True, label_visibility="collapsed", **state.keep("gl_view", EXPLORER))
    if view == EXPLORER:
        _explorer(market)
    else:
        _volatility(market)


# --- Greeks explorer ---------------------------------------------------------------------------------------

def _explorer(market: MarketContext) -> None:
    with layout.panel("greek_inputs"):
        layout.section("Inputs", "Shared with every other page. Option type, rate and dividend yield are in the sidebar.")
        option_sliders(market, "gl", ("spot", "strike", "days", "sigma_pct"), columns=4)
    p = state.inputs(market)
    values = greeks(p.spot, p.strike, p.T, p.r, p.sigma, p.q, p.option_type)
    st.html(rail([_greek_card(name, values[name]) for name in GREEK_INFO], minimum=170, extra_class="q-rail-greeks"))
    if p.T == 0 or p.sigma == 0:
        layout.notice("At expiry, or with zero volatility, delta is a step and the other Greeks are zero. Move the days or volatility slider to see them respond.", "caution")

    with layout.panel("greek_curve"):
        layout.section("Sensitivity explorer", "Pick a Greek and the input to move. Everything else stays where it is.")
        with layout.toolbar("greek_curve"):
            name = st.segmented_control("Greek", list(GREEK_INFO), required=True, wrap=True, **state.keep("gl_greek", "delta"), format_func=lambda g: f"{GREEK_INFO[g].symbol} {g.capitalize()}")
            against = st.segmented_control("Against", list(AGAINST), required=True, wrap=True, format_func=AGAINST.get, **state.keep("gl_against", "spot"))
        left, right = st.columns([0.64, 0.36])
        with left:
            table, xlabel, current, xformat = greek_table(name, against, p)
            fig = charts.greek_curve(table.iloc[:, 0].to_numpy(), table["Call"].to_numpy(), table["Put"].to_numpy(), name=name.capitalize(), xlabel=xlabel, current=current,
                                     selected=p.option_type, xformat=xformat, revision=f"{market.instrument.symbol}-{name}-{against}")
            plot.show(fig, "gl_curve_chart", title=f"{name.capitalize()} against {AGAINST[against].lower()}", subtitle=p.summary, source="Black-Scholes-Merton theoretical values",
                      filename=f"{market.file_stem}_{name}_vs_{against}", alt=f"{name.capitalize()} for a call and a put as the {AGAINST[against].lower()} changes.")
            plot.csv_button(table, f"{market.file_stem}_{name}_vs_{against}.csv", key="gl_csv")
        with right:
            _definition(name, values[name], p)

    with layout.panel("greek_surface"):
        layout.section(f"{name.capitalize()} surface", "The gold pin marks your current inputs. Drag to rotate, scroll to zoom.",
                       "The gold pin marks your current inputs. Tap the chart, then drag to rotate.")
        second = st.segmented_control("Second axis", ["Volatility", "Time to expiry"], required=True, **state.keep("gl_second", "Volatility"))
        _greek_surface(market, p, name, second)


def _greek_card(name: str, value: float) -> str:
    text = format_greek(value)
    digits = len(text.partition(".")[2])
    return card(name.capitalize(), number(value, digits, key=f"gl:{name}"), explain(name, value), symbol=GREEK_INFO[name].symbol)


def greek_table(name: str, against: str, p: OptionInputs, points: int = 181) -> tuple[pd.DataFrame, str, float, str | None]:
    """(table, axis title, current x, tick format) for one Greek while one input moves."""
    fixed = dict(S=p.spot, K=p.strike, T=p.T, r=p.r, sigma=p.sigma, q=p.q)
    if against == "spot":
        x = np.linspace(min(p.spot, p.strike) * 0.65, max(p.spot, p.strike) * 1.35, points)
        moved, current, label, fmt_ = {"S": x}, p.spot, "Underlying price", ",.0f" if p.spot >= 1000 else None
    elif against == "sigma":
        x = np.linspace(1.0, max(80.0, p.sigma * 150), points)
        moved, current, label, fmt_ = {"sigma": x / 100}, p.sigma * 100, "Volatility (%)", None
    elif against == "days":
        x = np.linspace(1.0, max(p.days * 1.5, 60.0), points)
        moved, current, label, fmt_ = {"T": x / 365}, float(p.days), "Days to expiry", None
    else:
        x = np.linspace(min(0.0, p.r * 100), max(15.0, p.r * 150), points)
        moved, current, label, fmt_ = {"r": x / 100}, p.r * 100, "Risk-free rate (%)", None
    args = fixed | moved
    table = pd.DataFrame({label: x, "Call": vec.greek(name, **args, option_type="call"), "Put": vec.greek(name, **args, option_type="put")})
    return table, label, current, fmt_


def _definition(name: str, value: float, p: OptionInputs) -> None:
    info = GREEK_INFO[name]
    st.html(f'<div class="q-define"><h3><em class="q-sym">{info.symbol}</em>{name.capitalize()}</h3><p>{html.escape(info.definition)}</p>'
            f'<dl><dt>Unit</dt><dd>{html.escape(info.unit)}</dd><dt>Now, for this {p.option_type}</dt><dd>{html.escape(explain(name, value))}</dd></dl></div>')
    with st.container(key="greek_formula"):
        for part in info.formula.split(r", \quad "):
            st.latex(part)


def _greek_surface(market: MarketContext, p: OptionInputs, name: str, second: str) -> None:
    spots = np.linspace(min(p.spot, p.strike) * 0.7, max(p.spot, p.strike) * 1.3, 56)
    x_axis = Axis("Underlying price", ",.2f", ticks=",.0f" if p.spot >= 1000 else None)
    if second == "Volatility":
        ys = np.linspace(max(p.sigma * 100 * 0.35, 3.0), max(p.sigma * 100 * 1.9, 20.0), 46)
        grid = sens.greek_grid(name, p.strike, p.T, p.r, p.sigma, p.q, p.option_type, spots, ys / 100)
        y_axis, here = Axis("Volatility", ".1f", "%"), p.sigma * 100
    else:
        ys = np.linspace(2.0, max(p.days * 1.4, 45.0), 46)
        grid = sens.greek_time_grid(name, p.strike, p.r, p.sigma, p.q, p.option_type, spots, ys / 365)
        y_axis, here = Axis("Days to expiry", ".0f"), float(p.days)
    value = greeks(p.spot, p.strike, p.T, p.r, p.sigma, p.q, p.option_type)[name]
    inside = ys[0] <= here <= ys[-1]
    fig = surface(spots, ys, grid, xaxis=x_axis, yaxis=y_axis, zaxis=Axis(name.capitalize(), ".4~g", ticks="~g"), point=(p.spot, here, value) if inside else None, height=560)
    plot.show(fig, "gl_surface_chart", title=f"{name.capitalize()} by underlying price and {second.lower()}", subtitle=p.summary, source="Black-Scholes-Merton theoretical values",
              filename=f"{market.file_stem}_{name}_surface", alt=f"3D surface of {name} over underlying price and {second.lower()} for a {p.option_type}.")


# --- Volatility analysis --------------------------------------------------------------------------------------

def _volatility(market: MarketContext) -> None:
    if not market.has_prices:
        layout.empty_state("Volatility analysis needs price history", "Pick another instrument, retry, or switch to the offline demo in the sidebar.")
        return
    days, close = market.instrument.periods_per_year, market.full_history["Close"]
    if len(log_returns(close)) < min(WINDOWS):
        layout.notice(f"Only {len(close)} daily closes are available. The shortest window needs {min(WINDOWS) + 1}.", "caution")
        return
    p = state.inputs(market)
    rolling = {w: rolling_volatility(close, w, days) for w in WINDOWS}
    current = rolling[20].dropna().iloc[-1]
    rank = percentile_rank(rolling[20], current)
    st.html(rail([
        card("Last 20 days", number(current * 100, 2, key="gl:v20", suffix="%"), "short-term, reacts quickly"),
        card("Last 60 days", _window_value(rolling[60], "gl:v60"), "used in pricing by default"),
        card("Last 252 days", _window_value(rolling[252], "gl:v252"), "one trading year"),
        card("20-day percentile", number(rank, 0, key="gl:rank", suffix="%"), "share of past readings at or below today's"),
        card("Used in pricing", number(p.sigma * 100, 2, key="gl:used", suffix="%"), p.vol_note),
    ], minimum=165))

    revision = f"{market.mode}-{market.instrument.symbol}"
    with layout.panel("vol_lines"):
        layout.section("Rolling volatility", "Longer windows are smoother and slower. Darker lines are longer windows.")
        chosen = st.pills("Windows", list(WINDOWS), selection_mode="multi", format_func=lambda w: f"{w} days", **state.keep("gl_windows", LINES_DEFAULT)) or [20]
        lines = {w: rolling[w].reindex(market.history.index) for w in chosen if rolling[w].reindex(market.history.index).notna().sum() > 1}
        if lines:
            plot.show(charts.volatility_lines(lines, revision=f"{revision}-{len(market.history)}", reference=(p.sigma * 100, f"In pricing<br>{p.sigma * 100:.1f}%")), "gl_lines_chart",
                      title="Rolling volatility", subtitle=market.instrument.name, source=market.source_note, morph=False, filename=f"{market.file_stem}_rolling_volatility",
                      alt=f"Rolling annualised volatility for windows of {', '.join(map(str, lines))} days.")
        else:
            layout.notice("Not enough history for the chosen windows. Pick a shorter one.", "caution")

    left, right = st.columns(2)
    cone = volatility_cone(close, WINDOWS, days)
    with left, layout.panel("vol_cone"):
        layout.section("Volatility cone", f"How high and low volatility has been over {len(close):,} days, for each window.")
        plot.show(charts.volatility_cone(cone, p.sigma * 100, revision), "gl_cone_chart", title="Volatility cone", subtitle=market.instrument.name, source=market.source_note, morph=False,
                  filename=f"{market.file_stem}_volatility_cone", alt="Range, middle half and median of realised volatility for each lookback window, with the latest reading.")
    with right, layout.panel("vol_hist"):
        layout.section("Distribution of 20-day volatility", f"Today's reading is higher than or equal to {rank:.0f}% of past ones.")
        plot.show(charts.volatility_histogram(rolling[20], current, 20, revision), "gl_hist_chart", title="Distribution of 20-day volatility", subtitle=market.instrument.name,
                  source=market.source_note, morph=False, filename=f"{market.file_stem}_volatility_distribution", alt="Histogram of 20-day rolling volatility with the latest reading marked.")

    with layout.panel("vol_table"):
        layout.section("Three ways to measure it", "Equal-weighted closes, closes weighted towards recent days, and the daily high-low range.")
        table = comparison_table(market)
        _comparison(table)
        layout.footnote("Close-to-close is what the pricing page uses. EWMA (decay 0.94) reacts fastest to a shock. Parkinson uses each day's high and low and ignores overnight gaps, "
                        "so it often reads lower for stocks.")
        plot.csv_button(table, f"{market.file_stem}_volatility.csv", key="gl_vol_csv")


def _window_value(series: pd.Series, key: str) -> str:
    clean = series.dropna()
    return number(clean.iloc[-1] * 100, 2, key=key, suffix="%") if len(clean) else "n/a"


def comparison_table(market: MarketContext) -> pd.DataFrame:
    """Volatility in percent by method and window. A window without enough data stays empty."""
    full, days = market.full_history, market.instrument.periods_per_year
    available, rows = len(log_returns(full["Close"])), []
    for window in WINDOWS:
        enough = available >= window
        rows.append({"Window (days)": window,
                     "Close-to-close (%)": historical_volatility(full["Close"], window, days) * 100 if enough else None,
                     "High-low range, Parkinson (%)": parkinson_volatility(full["High"], full["Low"], window, days) * 100 if enough else None})
    table = pd.DataFrame(rows)
    table["EWMA (%)"] = [ewma_volatility(full["Close"], periods_per_year=days).iloc[-1] * 100, *[None] * (len(rows) - 1)]
    table["Source"] = market.source_note
    return table


def _comparison(table: pd.DataFrame) -> None:
    ewma = table["EWMA (%)"].iloc[0]
    body = "".join(f"<tr><td>{int(row.iloc[0])} days</td><td>{fmt(row.iloc[1])}%</td><td>{fmt(row.iloc[2])}%</td></tr>" if pd.notna(row.iloc[1]) else
                   f"<tr><td>{int(row.iloc[0])} days</td><td colspan=2>not enough history</td></tr>" for _, row in table.iterrows())
    st.html('<div class="q-scroll"><table class="q-table"><thead><tr><th>Window</th><th>Close-to-close</th><th>High-low range (Parkinson)</th></tr></thead>'
            f'<tbody>{body}<tr class="q-total"><td>EWMA, all days</td><td>{fmt(ewma)}%</td><td></td></tr></tbody></table></div>')
