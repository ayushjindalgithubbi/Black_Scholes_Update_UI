"""2D Plotly charts. One shared layout, one series palette (components/theme.py), light surfaces only.

Headings live in the page, so figures carry no title of their own. The PNG export adds one."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from components.theme import (CORAL, CORAL_WASH, EMERALD, EMERALD_WASH, FONT_SANS, GOLD, INK, LINE, PAPER, SERIES,
                              SERIES_MUTED, SLATE, TEAL_WASH, WINDOW_RAMP, rgba)

GRID = "#EDEEF1"
AVERAGE_COLOURS = {20: SERIES[1], 50: SERIES[2], 200: SERIES[3]}


def _axis(title: str = "", fmt: str | None = None, **extra) -> dict:
    axis = dict(gridcolor=GRID, gridwidth=1, linecolor=LINE, tickcolor=LINE, ticklen=4, tickfont=dict(size=12, color=SLATE), zeroline=False,
                automargin=True, showgrid=True)
    if title:      # an empty title would still reserve space for itself
        axis["title"] = dict(text=title, font=dict(size=12.5, color=SLATE), standoff=10)
    if fmt:
        axis["tickformat"] = fmt
    return axis | extra


def _layout(height: int, *, x: dict | None = None, y: dict | None = None, revision: str = "keep", hover: str = "x unified",
            legend: bool = True, **extra) -> dict:
    return dict(
        template="none", height=height, autosize=True, paper_bgcolor=PAPER, plot_bgcolor=PAPER,
        font=dict(family=FONT_SANS, size=13, color=INK), margin=dict(l=6, r=14, t=34 if legend else 12, b=6),
        xaxis=x or _axis(showgrid=False), yaxis=y or _axis(), hovermode=hover, uirevision=revision, showlegend=legend,
        legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom", font=dict(size=12.5, color=INK),
                    bgcolor="rgba(255,255,255,0)", itemsizing="trace"),
        hoverlabel=dict(bgcolor=PAPER, bordercolor=LINE, font=dict(family=FONT_SANS, size=12.5, color=INK), namelength=-1),
        dragmode="zoom", bargap=0.08, modebar=dict(bgcolor="rgba(255,255,255,0)", color=SLATE, activecolor=SERIES[0]),
    ) | extra


def _line(x, y, name: str, colour: str, width: float = 2, dash: str | None = None, fmt: str = ",.2f", **extra) -> go.Scatter:
    return go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=colour, width=width, dash=dash, simplify=False),
                      hovertemplate=f"<b>%{{y:{fmt}}}</b>  {name}<extra></extra>", **extra)


LABEL_ROW = 17       # pixels taken by one row of labels above a plot


def _marker_line(x: float, label: str, *, colour: str = SLATE, dash: str = "6px,4px", row: int = 0, side: str = "left") -> tuple[dict, dict]:
    """A vertical reference line with its name at the top, in the given row of labels. Returned as (shape, annotation) so it
    can glide between runs."""
    shape = dict(type="line", x0=x, x1=x, y0=0, y1=1, xref="x", yref="paper", line=dict(color=colour, width=1.5, dash=dash), layer="below")
    note = dict(x=x, y=1, xref="x", yref="paper", text=label, showarrow=False, yanchor="bottom", xanchor=side, xshift=4 if side == "left" else -4, yshift=row * LABEL_ROW,
                font=dict(size=12, color=INK), bgcolor="rgba(255,255,255,0.85)")
    return shape, note


def _legend_above_labels(fig: go.Figure, rows: int = 1) -> None:
    """Lift the legend over the rows of labels. Plotly places legends by a share of the plot's height, so the gap in pixels
    travels along in `meta`, and assets/chart.js applies it to the height the chart really gets."""
    gap = rows * LABEL_ROW + 4
    plot_height = fig.layout.height - fig.layout.margin.t - 50        # 50: tick labels and the axis title
    fig.update_layout(legend_y=1 + gap / plot_height, meta=dict(legendGap=gap))


def _level(value: float, label: str) -> tuple[dict, dict]:
    """A horizontal reference line, named in the right margin so the label never covers data."""
    shape = dict(type="line", xref="paper", x0=0, x1=1, y0=value, y1=value, line=dict(color=SLATE, width=1.5, dash="6px,4px"), layer="below")
    note = dict(xref="paper", x=1, y=value, text=label, showarrow=False, xanchor="left", yanchor="middle", xshift=7, align="left", font=dict(size=12, color=INK))
    return shape, note


def _closed_days(index: pd.DatetimeIndex) -> list[dict]:
    """Hide weekends on the time axis, unless the instrument trades on them."""
    return [] if (index.dayofweek >= 5).any() else [dict(bounds=["sat", "mon"])]


# --- Market overview --------------------------------------------------------------------------------

def price_chart(full: pd.DataFrame, visible: pd.DataFrame, *, candles: bool, averages: Sequence[int], volume: bool,
                currency: str, revision: str, height: int = 460) -> go.Figure:
    """Price with optional moving averages and volume. Averages use the full history, so they start at the left edge."""
    rows = 2 if volume else 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.8, 0.2] if volume else None)
    fmt = ",.2f" if visible["Close"].iloc[-1] >= 10 else ",.4f"
    if candles:
        fig.add_trace(go.Candlestick(
            x=visible.index, open=visible["Open"], high=visible["High"], low=visible["Low"], close=visible["Close"], name="Price",
            increasing=dict(line=dict(color=EMERALD, width=1.2), fillcolor=EMERALD), decreasing=dict(line=dict(color=CORAL, width=1.2), fillcolor=CORAL),
            hoverlabel=dict(split=False), yhoverformat=fmt), row=1, col=1)
    else:
        fig.add_trace(_line(visible.index, visible["Close"], "Close", SERIES[0], 2, fmt=fmt), row=1, col=1)
    for window in averages:
        average = full["Close"].rolling(window).mean().reindex(visible.index)
        if average.notna().any():
            fig.add_trace(_line(visible.index, average, f"{window}-day average", AVERAGE_COLOURS[window], 1.6, fmt=fmt), row=1, col=1)
    if volume:
        fig.add_trace(go.Bar(x=visible.index, y=visible["Volume"], name="Volume", marker=dict(color=SERIES_MUTED, line_width=0),
                             showlegend=False, hovertemplate="<b>%{y:,.3s}</b>  Volume<extra></extra>"), row=2, col=1)
    layout = _layout(height, revision=revision, x=_axis(showgrid=False, rangeslider=dict(visible=False), rangebreaks=_closed_days(visible.index)),
                     y=_axis(f"Price ({currency})" if currency else "Price", ",.0f" if visible["Close"].max() >= 1000 else None))
    if volume:
        layout["xaxis"] |= dict(showticklabels=False, ticks="", matches="x2")
        layout["xaxis2"] = _axis(showgrid=False, rangebreaks=_closed_days(visible.index))
        layout["yaxis2"] = _axis("Volume", "~s", nticks=3)
    fig.update_layout(layout)
    return fig


def return_distribution(returns: pd.Series, revision: str, height: int = 320) -> go.Figure:
    """Histogram of daily log returns against a normal curve with the same mean and spread."""
    values = returns.to_numpy() * 100
    mean, spread = values.mean(), values.std(ddof=1)
    edges = np.histogram_bin_edges(values, bins="fd")
    count = int(np.clip(len(edges) - 1, 12, 60))
    counts, edges = np.histogram(values, bins=count)
    width = edges[1] - edges[0]
    centres = (edges[:-1] + edges[1:]) / 2
    grid = np.linspace(edges[0], edges[-1], 161)
    normal = np.exp(-0.5 * ((grid - mean) / spread) ** 2) / (spread * np.sqrt(2 * np.pi)) * len(values) * width
    fig = go.Figure([
        go.Bar(x=centres, y=counts, width=width * 0.9, name="Observed days", marker=dict(color=rgba(SERIES[0], 0.55), line_width=0),
               customdata=np.column_stack([edges[:-1], edges[1:]]),
               hovertemplate="<b>%{y} days</b><br>%{customdata[0]:.2f}% to %{customdata[1]:.2f}%<extra></extra>"),
        go.Scatter(x=grid, y=normal, name="Normal curve, same mean and spread", mode="lines", line=dict(color=SERIES[1], width=2), hoverinfo="skip"),
    ])
    fig.update_layout(_layout(height, revision=revision, hover="closest", x=_axis("Daily log return (%)", showgrid=False), y=_axis("Days")))
    return fig


def performance(close: pd.Series, drawdown: pd.Series, revision: str, height: int = 380) -> go.Figure:
    """Growth of 100 above, distance below the running peak underneath. Two panels, because the scales differ."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.62, 0.38])
    fig.add_trace(_line(close.index, close / close.iloc[0] * 100, "Value of 100 invested at the start", SERIES[0]), row=1, col=1)
    fig.add_trace(go.Scatter(x=drawdown.index, y=drawdown * 100, name="Below previous peak", mode="lines", line=dict(color=CORAL, width=1.4),
                             fill="tozeroy", fillcolor=CORAL_WASH, hovertemplate="<b>%{y:.2f}%</b>  Below previous peak<extra></extra>"), row=2, col=1)
    breaks = _closed_days(close.index)
    layout = _layout(height, revision=revision, x=_axis(showgrid=False, showticklabels=False, ticks="", matches="x2", rangebreaks=breaks), y=_axis("Growth of 100"))
    layout["xaxis2"] = _axis(showgrid=False, rangebreaks=breaks)
    layout["yaxis2"] = _axis("Drawdown (%)", nticks=4)
    fig.update_layout(layout)
    return fig


def volatility_lines(series: Mapping[int, pd.Series], revision: str, reference: tuple[float, str] | None = None,
                     height: int = 340) -> go.Figure:
    """Rolling volatility for one or more windows. Longer windows are darker."""
    windows = sorted(series)
    colours = [SERIES[0]] if len(windows) == 1 else [WINDOW_RAMP[round(i * (len(WINDOW_RAMP) - 1) / (len(windows) - 1))] for i in range(len(windows))]
    fig = go.Figure([_line(series[w].index, series[w] * 100, f"{w} days", colour, 2, fmt=".2f") for w, colour in zip(windows, colours)])
    layout = _layout(height, revision=revision, x=_axis(showgrid=False, rangebreaks=_closed_days(series[windows[0]].index)),
                     y=_axis("Annualised volatility (%)", rangemode="tozero"))
    if reference is not None:
        shape, note = _level(*reference)
        layout |= dict(shapes=[shape], annotations=[note], margin=dict(l=6, r=74, t=34, b=6))
    fig.update_layout(layout)
    return fig


# --- Pricing and payoffs ----------------------------------------------------------------------------

def value_curve(spots: np.ndarray, curves: Mapping[str, np.ndarray], *, spot: float, strike: float, premium: float, revision: str,
                height: int = 400) -> go.Figure:
    """Option value against the underlying: today, part-way to expiry, and at expiry."""
    styles = [dict(colour=SERIES[0], width=2.6), dict(colour=WINDOW_RAMP[0], width=1.8), dict(colour=SERIES[1], width=2)]
    fig = go.Figure([_line(spots, values, name, **style) for (name, values), style in zip(curves.items(), styles)])
    fig.add_trace(go.Scatter(x=[spot], y=[premium], mode="markers", name="Current price", showlegend=False,
                             marker=dict(size=11, color=SERIES[0], line=dict(color=PAPER, width=2)),
                             hovertemplate="<b>%{y:,.2f}</b>  at the current price<extra></extra>"))
    lines = [_marker_line(strike, "Strike", side="left" if strike >= spot else "right"),
             _marker_line(spot, "Current price", colour=GOLD, side="left" if spot > strike else "right")]
    fig.update_layout(_layout(height, revision=revision, x=_axis("Underlying price", _price_ticks(spot), showgrid=False, range=[spots[0], spots[-1]]),
                              y=_axis("Option value", _price_ticks(max(float(c.max()) for c in curves.values())), rangemode="tozero"), shapes=[s for s, _ in lines], annotations=[a for _, a in lines],
                              margin=dict(l=6, r=14, t=56, b=6)))
    _legend_above_labels(fig)
    return fig


def _price_ticks(level: float) -> str | None:
    return ",.0f" if level >= 1000 else None


def payoff_chart(prices: np.ndarray, at_expiry: np.ndarray, before: np.ndarray, before_label: str, *, spot: float,
                 strikes: Sequence[float], break_evens: Sequence[float], revision: str, height: int = 440) -> go.Figure:
    """Profit and loss at expiry with gains and losses shaded, and the model's profit on an earlier date."""
    fig = go.Figure([
        go.Scatter(x=prices, y=np.maximum(at_expiry, 0), mode="lines", line=dict(width=0), fill="tozeroy", fillcolor=EMERALD_WASH, hoverinfo="skip", showlegend=False),
        go.Scatter(x=prices, y=np.minimum(at_expiry, 0), mode="lines", line=dict(width=0), fill="tozeroy", fillcolor=CORAL_WASH, hoverinfo="skip", showlegend=False),
        _line(prices, before, before_label, SERIES[0], 1.8),
        _line(prices, at_expiry, "At expiry", INK, 2.6),
        go.Scatter(x=list(break_evens), y=[0] * len(break_evens), mode="markers", name="Break-even",
                   marker=dict(size=11, color=SERIES[1], line=dict(color=PAPER, width=2)), hovertemplate="<b>%{x:,.2f}</b>  Break-even<extra></extra>"),
    ])
    labels = ["Strike"] if len(strikes) == 1 else ["Lower strike", "Higher strike"]
    lines = [_marker_line(k, name, side="right" if i == 0 and len(strikes) > 1 else "left") for i, (k, name) in enumerate(zip(strikes, labels))]
    lines.append(_marker_line(spot, "Current price", colour=GOLD, row=1))
    zero = dict(type="line", xref="paper", x0=0, x1=1, y0=0, y1=0, line=dict(color=SLATE, width=1), layer="below")
    fig.update_layout(_layout(height, revision=revision, x=_axis("Underlying price at expiry", _price_ticks(spot), showgrid=False, range=[prices[0], prices[-1]]),
                              y=_axis("Profit or loss", _price_ticks(float(np.abs(at_expiry).max()))), shapes=[zero] + [s for s, _ in lines],
                              annotations=[a for _, a in lines], margin=dict(l=6, r=14, t=76, b=6)))
    _legend_above_labels(fig, rows=2)
    return fig


def smile(points: pd.DataFrame, *, model_vol: float, spot: float, revision: str, height: int = 320) -> go.Figure:
    """Implied volatility by strike, solved from listed prices. Columns: strike, implied (%), side."""
    fig = go.Figure()
    for side, colour in (("put", SERIES[1]), ("call", SERIES[0])):
        rows = points[points["side"] == side]
        fig.add_trace(go.Scatter(x=rows["strike"], y=rows["implied"], mode="markers", name=f"From listed {side}s",
                                 marker=dict(size=8, color=colour, line=dict(color=PAPER, width=1.5)),
                                 hovertemplate="<b>%{y:.1f}%</b><br>Strike %{x:,.2f}<extra></extra>"))
    line, note = _marker_line(spot, "Current price", colour=GOLD)
    level, tag = _level(model_vol, f"Model<br>{model_vol:.1f}%")
    fig.update_layout(_layout(height, revision=revision, hover="closest", x=_axis("Strike", _price_ticks(spot), showgrid=False),
                              y=_axis("Implied volatility (%)", rangemode="tozero"), shapes=[line, level], annotations=[note, tag],
                              margin=dict(l=6, r=60, t=56, b=6)))
    _legend_above_labels(fig)
    return fig


# --- Greeks and volatility --------------------------------------------------------------------------

def greek_curve(x: np.ndarray, call: np.ndarray, put: np.ndarray, *, name: str, xlabel: str, current: float, selected: str, revision: str,
                xformat: str | None = None, height: int = 380) -> go.Figure:
    """One Greek against one input, for the call and the put. Gamma and vega are equal for both, so one line is drawn."""
    same = np.allclose(call, put, rtol=1e-9, atol=1e-12)
    span = float(max(np.abs(call).max(), np.abs(put).max()))
    fmt = ",.4f" if span >= 0.01 else ".3~g"
    if same:
        traces = [_line(x, call, f"{name}, call and put", SERIES[0], 2.6, fmt=fmt)]
        value = np.interp(current, x, call)
    else:
        traces = [_line(x, call, f"{name}, call", SERIES[0], 2.6 if selected == "call" else 1.8, fmt=fmt),
                  _line(x, put, f"{name}, put", SERIES[1], 2.6 if selected == "put" else 1.8, fmt=fmt)]
        value = np.interp(current, x, call if selected == "call" else put)
    fig = go.Figure(traces)
    colour = SERIES[0] if same or selected == "call" else SERIES[1]
    fig.add_trace(go.Scatter(x=[current], y=[value], mode="markers", showlegend=False, marker=dict(size=11, color=colour, line=dict(color=PAPER, width=2)),
                             hovertemplate=f"<b>%{{y:{fmt}}}</b>  at the current input<extra></extra>"))
    line, note = _marker_line(current, "Current input", colour=GOLD, side="left" if current < (x[0] + x[-1]) / 2 else "right")
    fig.update_layout(_layout(height, revision=revision, x=_axis(xlabel, xformat, showgrid=False, range=[x[0], x[-1]]), y=_axis(name),
                              shapes=[line], annotations=[note], margin=dict(l=6, r=14, t=56, b=6)))
    _legend_above_labels(fig)
    return fig


def volatility_cone(cone: pd.DataFrame, model_vol: float | None, revision: str, height: int = 340) -> go.Figure:
    """Range of realised volatility per lookback window, with today's reading on top."""
    x = [f"{w} days" for w in cone["window"]]

    def pct(column: str) -> np.ndarray:
        return cone[column].to_numpy() * 100

    band = dict(mode="lines", line=dict(width=0), hoverinfo="skip")
    fig = go.Figure([
        go.Scatter(x=x, y=pct("max"), showlegend=False, **band),
        go.Scatter(x=x, y=pct("min"), name="Full range", fill="tonexty", fillcolor=TEAL_WASH, **band),
        go.Scatter(x=x, y=pct("p75"), showlegend=False, **band),
        go.Scatter(x=x, y=pct("p25"), name="Middle half", fill="tonexty", fillcolor=rgba(SERIES[0], 0.28), **band),
        _line(x, pct("median"), "Median", SERIES[0], 2, fmt=".2f"),
        go.Scatter(x=x, y=pct("current"), mode="markers+lines", name="Now", line=dict(color=SERIES[1], width=2),
                   marker=dict(size=9, color=SERIES[1], line=dict(color=PAPER, width=2)),
                   customdata=np.column_stack([pct("min"), pct("max")]),
                   hovertemplate="<b>%{y:.2f}</b>  Now<br>Range %{customdata[0]:.1f} to %{customdata[1]:.1f}<extra></extra>"),
    ])
    layout = _layout(height, revision=revision, x=_axis("Lookback window", showgrid=False), y=_axis("Annualised volatility (%)", rangemode="tozero"))
    if model_vol is not None:
        shape, note = _level(model_vol, f"In pricing<br>{model_vol:.1f}%")
        layout |= dict(shapes=[shape | dict(layer="above")], annotations=[note], margin=dict(l=6, r=74, t=34, b=6))
    fig.update_layout(layout)
    return fig


def volatility_histogram(rolling: pd.Series, current: float, window: int, revision: str, height: int = 340) -> go.Figure:
    """How often each level of rolling volatility occurred."""
    values = rolling.dropna().to_numpy() * 100
    counts, edges = np.histogram(values, bins=min(40, max(10, int(np.sqrt(len(values)) * 1.4))))
    width = edges[1] - edges[0]
    fig = go.Figure(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts / counts.sum() * 100, width=width * 0.9, marker=dict(color=rgba(SERIES[0], 0.55), line_width=0),
                           customdata=np.column_stack([edges[:-1], edges[1:]]),
                           hovertemplate="<b>%{y:.1f}% of days</b><br>Volatility %{customdata[0]:.1f}% to %{customdata[1]:.1f}%<extra></extra>"))
    line, note = _marker_line(current * 100, f"Now {current * 100:.1f}%", colour=SERIES[1])
    fig.update_layout(_layout(height, revision=revision, hover="closest", legend=False, x=_axis(f"{window}-day volatility (%)", showgrid=False),
                              y=_axis("Share of days (%)"), shapes=[line], annotations=[note], margin=dict(l=6, r=14, t=30, b=6)))
    return fig
