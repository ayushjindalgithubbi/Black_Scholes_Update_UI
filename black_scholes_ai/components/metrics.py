"""Figures and stat rails, rendered as HTML so they follow the design system.

Numbers carry their raw value in data attributes. assets/motion.js uses those to roll a figure from its previous value
to the new one. The text in the page is always the final, correct value, with or without JavaScript."""
from __future__ import annotations

import html
import math

import streamlit as st

MINUS = "\u2212"
NOT_AVAILABLE = "n/a"


def _missing(x) -> bool:
    return x is None or x != x


def fmt(x, digits: int = 2, prefix: str = "", suffix: str = "", signed: bool = False) -> str:
    """1234.5 -> '1,234.50'. None and NaN become 'n/a'. `signed` adds a plus to positive values."""
    if _missing(x):
        return NOT_AVAILABLE
    if math.isinf(x):
        return "Unlimited"
    sign = MINUS if round(x, digits) < 0 else "+" if signed and round(x, digits) > 0 else ""
    return f"{prefix}{sign}{abs(x):,.{digits}f}{suffix}"


def price_digits(x) -> int:
    """Decimals for a price: two normally, more for instruments quoted in fractions of a unit (currencies)."""
    if _missing(x) or x == 0 or math.isinf(x) or abs(x) >= 10:
        return 2
    return 4 if abs(x) >= 0.01 else 6


def fmt_price(x, reference=None, signed: bool = False) -> str:
    """Format a price with the precision its instrument is quoted in. `reference` sets the scale (usually the spot)."""
    return fmt(x, price_digits(reference if reference is not None else x), signed=signed)


def sign_tone(x) -> str:
    if _missing(x) or x == 0:
        return ""
    return "pos" if x > 0 else "neg"


def number(x, digits: int = 2, key: str = "", prefix: str = "", suffix: str = "", signed: bool = False) -> str:
    """HTML for one figure. With a key, the figure animates from its previous value when it changes."""
    text = html.escape(fmt(x, digits, prefix, suffix, signed))
    if not key or _missing(x) or math.isinf(x):
        return f"<span>{text}</span>"
    x = float(x)      # NumPy scalars print as np.float64(...), which the script could not read
    return (f'<span class="q-num" data-key="{html.escape(key)}" data-value="{x!r}" data-digits="{digits}" '
            f'data-prefix="{html.escape(prefix)}" data-suffix="{html.escape(suffix)}" data-signed="{int(signed)}">{text}</span>')


def card(label: str, value: str, sub: str = "", tone: str = "", symbol: str = "") -> str:
    """One cell of a stat rail. `value` may be HTML from number(); plain text is escaped by the caller's fmt()."""
    cls = f" {tone}" if tone in ("pos", "neg") else ""
    mark = f'<em class="q-sym">{html.escape(symbol)}</em>' if symbol else ""
    note = f'<div class="q-stat-note">{html.escape(sub)}</div>' if sub else ""
    return (f'<div class="q-stat"><div class="q-stat-label">{mark}{html.escape(label)}</div>'
            f'<div class="q-stat-value{cls}">{value}</div>{note}</div>')


def rail(cards: list[str], minimum: int = 150, extra_class: str = "") -> str:
    return f'<div class="q-rail {extra_class}" style="--q-min:{minimum}px">{"".join(cards)}</div>'


def row(cards: list[str], minimum: int = 150, extra_class: str = "") -> None:
    """A single panel split into cells by hairlines. Cells wrap on narrow screens."""
    st.html(rail(cards, minimum, extra_class))


def split_bar(parts: list[tuple[str, float, str]], label: str) -> str:
    """A thin bar dividing one amount into named parts: [(name, share 0..1, css class)]."""
    segments = "".join(f'<i class="{css}" style="flex-grow:{max(share, 0):.6f}"></i>' for _, share, css in parts if share > 0)
    legend = "".join(f'<li><b class="{css}"></b>{html.escape(name)} {share * 100:.0f}%</li>' for name, share, css in parts)
    return f'<div class="q-split" role="img" aria-label="{html.escape(label)}">{segments}</div><ul class="q-split-key">{legend}</ul>'
