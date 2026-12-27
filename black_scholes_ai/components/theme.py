"""Design tokens. The stylesheet, the Plotly charts and the tests all read their colours from here.

`.streamlit/config.toml` repeats a few of these values because Streamlit reads that file on its own.
tests/test_theme.py fails if the two ever drift apart.
"""
from __future__ import annotations

# --- Surfaces -------------------------------------------------------------------------------
IVORY = "#F7F5EF"        # page background
PAPER = "#FFFFFF"        # panels, sidebar, charts
PARCHMENT = "#FBFAF6"    # insets, table headers, 3D walls
SAND = "#EFEBE1"         # tracks, hover on ivory
LINE = "#E5E7EB"         # borders on white
LINE_WARM = "#E4DFD3"    # hairlines on ivory

# --- Ink ------------------------------------------------------------------------------------
INK = "#172B4D"          # primary text
SLATE = "#667085"        # secondary text (4.6:1 on ivory, 5.0:1 on white)

# --- Accents --------------------------------------------------------------------------------
TEAL = "#148A83"         # primary accent for graphics
TEAL_INK = "#0F736D"     # same hue, dark enough for text and for white labels on buttons
TEAL_WASH = "#E9F4F2"
GOLD = "#C5A46D"         # secondary accent: markers, active navigation
GOLD_INK = "#7F6230"
GOLD_WASH = "#FBF6EA"

# --- Status: only ever used for values that mean up/down or pass/fail ------------------------
EMERALD = "#16865D"
EMERALD_INK = "#147A55"  # the same green, a step darker for text (5.1:1 on parchment)
EMERALD_WASH = "#EAF5F0"
CORAL = "#D95D5D"
CORAL_INK = "#C04545"    # coral is 3.7:1 on white, so text uses this darker step
CORAL_WASH = "#FCF0EF"

# --- Chart series ---------------------------------------------------------------------------
# Fixed order, never cycled. Teal and gold are the brand hues stepped until every pair stays apart for
# colour-blind readers (worst pair 11.2 in OKLab x100, target 8) and clears 3:1 against white.
SERIES = ("#089189", "#B4842B", "#2C57A0", "#8A3A5E")
SERIES_MUTED = "#B9C0CC"   # context lines that support the main series

# Short to long lookback windows are an ordered quantity, so they get one hue from light to dark.
WINDOW_RAMP = ("#7CC4BE", "#35A199", "#0F7C75", "#0B5350")

# Sequential scale for the 3D surfaces: champagne, sage, teal, navy. Lightness falls at every step, so height
# reads correctly in greyscale too.
SURFACE_SCALE = (
    (0.00, "#F6ECD6"),
    (0.18, "#E6D3A6"),
    (0.38, "#B4C3A0"),
    (0.58, "#62A99C"),
    (0.78, "#1D7F86"),
    (1.00, "#22406E"),
)

FONT_SANS = "Commissioner, 'Segoe UI', system-ui, -apple-system, sans-serif"
FONT_MATH = "'STIX Two Text', 'Cambria Math', 'Times New Roman', serif"


def css_variables() -> str:
    """The tokens as CSS custom properties, injected ahead of assets/theme.css."""
    names = {
        "ivory": IVORY, "paper": PAPER, "parchment": PARCHMENT, "sand": SAND, "line": LINE, "line-warm": LINE_WARM,
        "ink": INK, "slate": SLATE, "teal": TEAL, "teal-ink": TEAL_INK, "teal-wash": TEAL_WASH,
        "gold": GOLD, "gold-ink": GOLD_INK, "gold-wash": GOLD_WASH,
        "emerald": EMERALD, "emerald-ink": EMERALD_INK, "emerald-wash": EMERALD_WASH,
        "coral": CORAL, "coral-ink": CORAL_INK, "coral-wash": CORAL_WASH,
        "font-sans": FONT_SANS, "font-math": FONT_MATH,
    }
    return ":root{" + "".join(f"--{key}:{value};" for key, value in names.items()) + "}"


def plotly_scale() -> list[list]:
    return [[stop, colour] for stop, colour in SURFACE_SCALE]


def rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    return f"rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {alpha:g})"
