"""Page furniture: stylesheet, headers, panels, notices and the instrument strip."""
from __future__ import annotations

import html
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import numpy as np
import streamlit as st

from components.context import MarketContext
from components.metrics import fmt, fmt_price, number, price_digits, sign_tone
from components.theme import GOLD, TEAL, css_variables
from modules import vectorized as vec

ASSETS = Path(__file__).resolve().parents[1] / "assets"

_motion = st.components.v2.component("quant_motion", js=(ASSETS / "motion.js").read_text(encoding="utf-8"), isolate_styles=False)


@lru_cache(maxsize=1)
def _stylesheet(modified: int) -> str:
    return f"<style>{css_variables()}{(ASSETS / 'theme.css').read_text(encoding='utf-8')}</style>"


def inject_css() -> None:
    """The stylesheet is read once and again whenever the file changes, so edits only need a browser refresh."""
    st.html(_stylesheet((ASSETS / "theme.css").stat().st_mtime_ns))


def enable_motion() -> None:
    """Turns on the rolling figures. Mounted once, at the end of the page."""
    _motion(key="quant_motion")


# --- Signature drawing: call values settling onto the payoff as expiry approaches ----------------------

def svg_image(svg: str, css_class: str) -> str:
    """An SVG as a decorative image. st.html removes inline SVG, but data URIs in <img> are allowed."""
    return f'<img class="{css_class}" src="data:image/svg+xml,{quote(svg)}" alt="">'


@lru_cache(maxsize=1)
def _decay_lines() -> str:
    """The textbook picture behind the whole app, drawn from the pricing engine itself: each line is a call's value
    for a shorter time to expiry, ending in the kinked payoff."""
    spot = np.linspace(55, 145, 91)
    lines = [(vec.price(spot, 100.0, years, 0.0, 0.32), GOLD, opacity, 1.3)
             for years, opacity in ((1.6, 0.40), (0.9, 0.48), (0.48, 0.56), (0.22, 0.66), (0.08, 0.78))]
    lines.append((np.maximum(spot - 100.0, 0.0), TEAL, 0.85, 1.8))
    x, top = (spot - 55) / 90 * 400, lines[0][0].max()
    paths = "".join(f'<path d="M{" L".join(f"{a:.1f} {104 - v / top * 98:.1f}" for a, v in zip(x, values))}" stroke="{colour}" '
                    f'stroke-opacity="{opacity}" stroke-width="{width}"/>' for values, colour, opacity, width in lines)
    return svg_image(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 110" width="400" height="110" fill="none">{paths}</svg>', "q-decay")


@lru_cache(maxsize=1)
def _brand() -> str:
    mark = svg_image((ASSETS / "icon.svg").read_text(encoding="utf-8").strip(), "q-mark")
    return f'<div class="q-brand">{mark}<div><strong>Black\u2013Scholes</strong><span>AI Quantitative Platform</span></div></div>'


def brand() -> None:
    st.html(_brand())


def page_header(title: str, subtitle: str) -> None:
    st.html(f'<header class="q-page"><div><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>{_decay_lines()}</header>')


def section(title: str, note: str = "", touch_note: str = "") -> None:
    """Heading at the top of a panel. `note` is one short line of context, and `touch_note` replaces it on touch screens."""
    words = html.escape(note)
    if touch_note:
        words = f'<span class="q-mouse">{words}</span><span class="q-touch">{html.escape(touch_note)}</span>'
    text = f"<p>{words}</p>" if note else ""
    st.html(f'<div class="q-section"><h2>{html.escape(title)}</h2>{text}</div>')


def panel(name: str):
    """A white panel. Use as a context manager. Names must be unique on a page."""
    return st.container(key=f"panel_{name}")


def toolbar(name: str):
    """Controls in one row that wraps when space runs out."""
    return st.container(key=f"tools_{name}", horizontal=True, vertical_alignment="bottom", gap="small")


def footnote(text: str) -> None:
    st.html(f'<p class="q-foot">{html.escape(text)}</p>')


def notice(text: str, kind: str = "info") -> None:
    """A quiet inline note: 'info', 'caution' or 'pass'."""
    st.html(f'<div class="q-note {kind}" role="note">{html.escape(text)}</div>')


def empty_state(title: str, text: str) -> None:
    st.html(f'<div class="q-empty">{_decay_lines()}<h2>{html.escape(title)}</h2><p>{html.escape(text)}</p></div>')


# --- Instrument strip ---------------------------------------------------------------------------------

def _tags(market: MarketContext) -> str:
    instrument = market.instrument
    items = [instrument.venue, instrument.type_label if instrument.quote_type else "", market.currency]
    tags = "".join(f"<li>{html.escape(item)}</li>" for item in items if item)
    ticker = f'<li class="q-ticker">{html.escape(instrument.symbol)}</li>' if instrument.name != instrument.symbol else ""
    return f'<ul class="q-tags">{ticker}{tags}</ul>' if ticker or tags else ""


def _status(market: MarketContext) -> str:
    if market.status is None:
        return '<span class="q-badge off">No market data</span>'
    if market.status.mode == "demo":
        return '<span class="q-badge sim">Simulated data</span><small>Not market prices</small>'
    label = "Delayed daily bar" if market.status.freshness == "latest" else "Historical daily bars"
    return f'<span class="q-badge delayed">{label}</span><small>Retrieved {html.escape(market.status.retrieved_at)}</small>'


def instrument_strip(market: MarketContext) -> None:
    """Which instrument every number on the page refers to, with its last close and data status."""
    snap = market.snapshot
    price = ""
    if snap.latest_price is not None:
        digits = price_digits(snap.latest_price)
        arrow = "\u25b2" if (snap.change or 0) > 0 else "\u25bc" if (snap.change or 0) < 0 else ""
        change = (f'<span class="q-change {sign_tone(snap.change)}">{arrow} {fmt_price(abs(snap.change), snap.latest_price)} '
                  f'({fmt(abs(snap.change_pct))}%)</span>' if snap.change is not None else "")
        price = (f'<div class="q-quote"><div>{number(snap.latest_price, digits, key="strip:price")}{change}</div>'
                 f'<small>Close on {html.escape(snap.last_bar or "")}</small></div>')
    st.html(f'<section class="q-strip" aria-label="Selected instrument"><div class="q-id"><strong>{html.escape(market.instrument.name)}'
            f'</strong>{_tags(market)}</div>{price}<div class="q-status">{_status(market)}</div></section>')
