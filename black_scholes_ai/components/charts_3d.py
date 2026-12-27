"""3D Plotly surfaces: one stage, one light colour scale, and a marker that ties the surface to the current inputs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go

from components.theme import FONT_SANS, GOLD, INK, LINE, LINE_WARM, PAPER, PARCHMENT, SERIES, SLATE, plotly_scale

PIN = SERIES[1]         # the deeper gold from the series palette, which holds up against every colour on the surface
PIN_LIFT = 0.13         # height of the pin as a share of the vertical range


@dataclass(frozen=True)
class Axis:
    title: str
    fmt: str = ",.2f"       # hover format
    suffix: str = ""
    ticks: str | None = None


def _inner_ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round tick positions that stay clear of both ends. Labels of two axes meet at each corner of the stage, and
    ticks right at the ends would print on top of each other."""
    raw = (high - low) / count
    power = 10.0 ** np.floor(np.log10(raw))
    step = power * min((1.0, 2.0, 2.5, 5.0, 10.0), key=lambda m: abs(m * power - raw))
    margin = (high - low) * 0.06
    first = np.ceil((low + margin) / step) * step
    return [round(float(v), 10) for v in np.arange(first, high - margin + step * 1e-6, step)]


def _scene_axis(axis: Axis, values: tuple[float, float], inner: bool = True) -> dict:
    out = dict(title=dict(text=axis.title, font=dict(size=13, color=INK)), tickfont=dict(size=11.5, color=SLATE), gridcolor=LINE_WARM,
               linecolor=LINE_WARM, zeroline=False, showbackground=True, backgroundcolor=PARCHMENT, showspikes=True, spikecolor=GOLD,
               spikethickness=1.5, spikesides=False, nticks=6, range=list(values), ticksuffix=axis.suffix)
    if axis.ticks:
        out["tickformat"] = axis.ticks
    if inner:
        out |= dict(tickmode="array", tickvals=_inner_ticks(*values))
    return out


def surface(x: np.ndarray, y: np.ndarray, z: np.ndarray, *, xaxis: Axis, yaxis: Axis, zaxis: Axis, point: tuple[float, float, float] | None = None,
            z_range: tuple[float, float] | None = None, pin_top: float | None = None, contours: bool = True, camera: tuple[float, float, float] = (-1.15, -1.5, 0.72),
            height: int = 600) -> go.Figure:
    """A surface over the grid x (columns) by y (rows).

    `point` marks where the current inputs sit. Playback fixes the vertical scale with `z_range`, so the surface visibly
    changes size, and passes the highest value the pin will reach as `pin_top`.
    """
    low, high = z_range or (float(z.min()), float(z.max()))
    span = (high - low) or max(abs(high), 1.0) * 0.1
    floor = 0.0 if low >= 0 else low - span * 0.04
    lift = span * PIN_LIFT
    highest = pin_top if pin_top is not None else point[2] if point is not None else low
    top = max(high + span * 0.04, highest + lift * 1.2)
    lines = dict(show=contours, usecolormap=False, color="rgba(23,43,77,0.13)", width=1, highlight=True, highlightcolor=INK, highlightwidth=2)

    def every(values: np.ndarray, count: int) -> dict:
        start, end = float(values[0]), float(values[-1])
        return dict(start=start, end=end, size=(end - start) / count or 1.0)

    fig = go.Figure(go.Surface(
        x=x, y=y, z=z, cmin=low, cmax=high if high > low else low + 1e-9, colorscale=plotly_scale(),
        contours=dict(x=lines | every(x, 14), y=lines | every(y, 10),
                      z=dict(show=contours, usecolormap=True, project=dict(z=True), width=1.5, highlight=False)),
        lighting=dict(ambient=0.66, diffuse=0.46, specular=0.06, roughness=0.8, fresnel=0.05), lightposition=dict(x=-2000, y=-3000, z=6000),
        colorbar=dict(orientation="h", x=0.5, xanchor="center", y=0.0, yanchor="bottom", len=0.42, thickness=8, outlinewidth=0, ypad=6,
                      tickfont=dict(size=11.5, color=SLATE), tickformat=zaxis.ticks, nticks=5),
        hovertemplate=(f"<b>%{{z:{zaxis.fmt}}}{zaxis.suffix}</b>  {zaxis.title}<br>{xaxis.title} %{{x:{xaxis.fmt}}}{xaxis.suffix}<br>"
                       f"{yaxis.title} %{{y:{yaxis.fmt}}}{yaxis.suffix}<extra></extra>")))
    if point is not None:
        # A pin standing on the surface stays visible from every angle. A dot at the exact height would sink into it.
        px, py, pz = point
        fig.add_trace(go.Scatter3d(x=[px], y=[py], z=[pz + lift], customdata=[pz], mode="markers", marker=dict(size=8, color=PIN, line=dict(color=PAPER, width=2)),
                                   hovertemplate=f"<b>%{{customdata:{zaxis.fmt}}}{zaxis.suffix}</b>  {zaxis.title} at your inputs<extra></extra>", showlegend=False))
        fig.add_trace(go.Scatter3d(x=[px, px], y=[py, py], z=[pz, pz + lift], mode="lines", line=dict(color=PIN, width=5), hoverinfo="skip", showlegend=False))
    eye = dict(zip("xyz", camera))
    fig.update_layout(
        template="none", height=height, autosize=True, paper_bgcolor=PAPER, font=dict(family=FONT_SANS, size=13, color=INK), margin=dict(l=0, r=0, t=0, b=0),
        hoverlabel=dict(bgcolor=PAPER, bordercolor=LINE, font=dict(family=FONT_SANS, size=12.5, color=INK)), uirevision="camera",
        modebar=dict(bgcolor="rgba(255,255,255,0)", color=SLATE, activecolor=SERIES[0]),
        scene=dict(xaxis=_scene_axis(xaxis, (float(x[0]), float(x[-1]))), yaxis=_scene_axis(yaxis, (float(y[0]), float(y[-1]))),
                   zaxis=_scene_axis(zaxis, (floor, top), inner=False), bgcolor=PAPER, aspectmode="manual", aspectratio=dict(x=1.32, y=1.15, z=0.88),
                   camera=dict(eye=eye, center=dict(x=0, y=0, z=-0.22)), uirevision="camera", dragmode="turntable"))
    return fig


def pin_lift(z_range: tuple[float, float]) -> float:
    """How far the pin's head stands above the surface for a given vertical scale."""
    return (z_range[1] - z_range[0]) * PIN_LIFT
