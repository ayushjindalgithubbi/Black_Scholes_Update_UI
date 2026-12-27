"""The design system: one set of colours, light everywhere, readable text."""
import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from components import charts, charts_3d, theme
from modules import vectorized as vec

ROOT = Path(__file__).resolve().parents[1]
CONFIG = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
CSS = re.sub(r"/\*.*?\*/", "", (ROOT / "assets" / "theme.css").read_text(encoding="utf-8"), flags=re.S)


def channels(colour):
    if colour.startswith("rgba"):
        r, g, b, a = (float(v) for v in re.findall(r"[\d.]+", colour))
        return [c * a + 255 * (1 - a) for c in (r, g, b)]                  # as seen on a white panel
    h = {"#fff": "#ffffff", "#000": "#000000"}.get(colour.lower(), colour).lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def luminance(colour):
    linear = [c / 255 / 12.92 if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in channels(colour)]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(a, b):
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


# --- One source of truth -----------------------------------------------------------------------------

@pytest.mark.parametrize("key, token", [
    ("backgroundColor", theme.IVORY), ("secondaryBackgroundColor", theme.PAPER), ("textColor", theme.INK), ("primaryColor", theme.TEAL_INK),
    ("linkColor", theme.TEAL_INK), ("borderColor", theme.LINE), ("greenColor", theme.EMERALD), ("redColor", theme.CORAL_INK), ("blueColor", theme.TEAL),
    ("grayColor", theme.SLATE), ("yellowBackgroundColor", theme.GOLD_WASH), ("blueBackgroundColor", theme.TEAL_WASH), ("redBackgroundColor", theme.CORAL_WASH),
    ("dataframeHeaderBackgroundColor", theme.PARCHMENT),
])
def test_streamlit_theme_uses_the_same_tokens(key, token):
    assert CONFIG["theme"][key] == token


def test_every_css_variable_is_defined():
    defined = set(re.findall(r"--([a-z-]+):", theme.css_variables())) | {"q-min", "qc-height", "fill"}
    assert set(re.findall(r"var\(--([a-z-]+)", CSS)) <= defined


def test_font_files_are_bundled_with_their_licences():
    for face in CONFIG["theme"]["fontFaces"]:
        assert (ROOT / face["url"].removeprefix("app/")).is_file(), face["url"]
    assert len(list((ROOT / "static" / "fonts").glob("*OFL*"))) == 2


# --- Light everywhere ----------------------------------------------------------------------------------

def test_the_app_is_light_whatever_the_browser_prefers():
    assert CONFIG["theme"]["base"] == "light"
    assert "dark" not in CONFIG["theme"]
    assert "prefers-color-scheme" not in CSS


def test_no_dark_surface_in_the_stylesheet():
    """Only the Play button and an 8-pixel status dot are filled with a strong colour. Every other background is light."""
    tokens = dict(re.findall(r"--([a-z-]+):([^;]+);", theme.css_variables()))
    allowed_dark = {theme.TEAL_INK, "#0C5F5A", theme.SLATE}
    for block in re.findall(r"background(?:-color)?:\s*([^;}]+)", CSS):
        block = re.sub(r"var\(--([a-z-]+)[^)]*\)", lambda m: tokens.get(m.group(1), ""), block)
        for colour in re.findall(r"#[0-9A-Fa-f]{3,6}\b", block):
            assert luminance(colour) > 0.17 or colour in allowed_dark, f"dark background {colour}"


def sample_figures():
    idx = pd.bdate_range("2026-01-01", periods=120)
    close = pd.Series(np.linspace(100, 120, 120) + np.sin(np.arange(120)), index=idx)
    bars = pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 1000}, index=idx)
    returns, x = np.log(close / close.shift()).dropna(), np.linspace(60, 140, 41)
    from modules.volatility import drawdown, rolling_volatility, volatility_cone
    rolling = rolling_volatility(close, 20)
    grid = vec.price(x[None, :], 100, 0.5, 0.05, np.linspace(0.1, 0.5, 21)[:, None])
    axis = charts_3d.Axis("Axis")
    return {
        "price": charts.price_chart(bars, bars, candles=False, averages=[20, 50], volume=True, currency="INR", revision="r"),
        "candles": charts.price_chart(bars, bars, candles=True, averages=[], volume=False, currency="", revision="r"),
        "returns": charts.return_distribution(returns, "r"),
        "performance": charts.performance(close, drawdown(close), "r"),
        "volatility": charts.volatility_lines({20: rolling}, "r", reference=(20.0, "Model")),
        "value": charts.value_curve(x, {"Today": x, "Half": x, "At expiry": x}, spot=100, strike=100, premium=5, revision="r"),
        "payoff": charts.payoff_chart(x, x - 100, x - 99, "Today", spot=100, strikes=[100], break_evens=[100], revision="r"),
        "smile": charts.smile(pd.DataFrame({"strike": [90, 110], "implied": [25, 22], "side": ["put", "call"]}), model_vol=20, spot=100, revision="r"),
        "greek": charts.greek_curve(x, x, -x, name="Delta", xlabel="Price", current=100, selected="call", revision="r"),
        "cone": charts.volatility_cone(volatility_cone(close, (20, 30)), 20.0, "r"),
        "histogram": charts.volatility_histogram(rolling, 0.1, 20, "r"),
        "surface": charts_3d.surface(x, np.linspace(10, 50, 21), grid, xaxis=axis, yaxis=axis, zaxis=axis, point=(100, 20, 6)),
    }


FIGURES = sample_figures()


@pytest.mark.parametrize("name", FIGURES)
def test_every_chart_is_drawn_on_white(name):
    layout = FIGURES[name].to_plotly_json()["layout"]
    assert layout["paper_bgcolor"] == theme.PAPER
    if "scene" in layout:
        assert layout["scene"]["bgcolor"] == theme.PAPER
        assert all(layout["scene"][axis]["backgroundcolor"] == theme.PARCHMENT for axis in ("xaxis", "yaxis", "zaxis"))
    else:
        assert layout["plot_bgcolor"] == theme.PAPER


@pytest.mark.parametrize("name", FIGURES)
def test_every_chart_names_its_axes(name):
    layout = FIGURES[name].to_plotly_json()["layout"]
    space = layout.get("scene", layout)
    vertical = [axis for key, axis in space.items() if key.startswith("zaxis" if "scene" in layout else "yaxis")]
    assert vertical and all(axis["title"]["text"] for axis in vertical)


# --- Readable --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("ink", [theme.INK, theme.SLATE, theme.TEAL_INK, theme.EMERALD_INK, theme.CORAL_INK])
@pytest.mark.parametrize("surface", [theme.PAPER, theme.PARCHMENT])
def test_text_colours_reach_the_accessible_contrast(ink, surface):
    assert contrast(ink, surface) >= 4.5


@pytest.mark.parametrize("ink, surface", [(theme.INK, theme.IVORY), (theme.SLATE, theme.IVORY), (theme.GOLD_INK, theme.GOLD_WASH), (theme.TEAL_INK, theme.TEAL_WASH), ("#FFFFFF", theme.TEAL_INK)])
def test_text_on_tinted_surfaces_reaches_the_accessible_contrast(ink, surface):
    assert contrast(ink, surface) >= 4.5


def test_chart_series_stand_out_from_the_page():
    assert all(contrast(colour, theme.PAPER) >= 3.0 for colour in theme.SERIES)
    assert len(set(theme.SERIES)) == len(theme.SERIES)


def test_surface_scale_darkens_at_every_step():
    """Height must still read correctly in greyscale and for colour-blind readers."""
    shades = [luminance(colour) for _, colour in theme.SURFACE_SCALE]
    assert shades == sorted(shades, reverse=True) and len(set(shades)) == len(shades)
    assert [stop for stop, _ in theme.SURFACE_SCALE] == sorted(stop for stop, _ in theme.SURFACE_SCALE)


def test_motion_can_be_switched_off():
    assert "prefers-reduced-motion: reduce" in CSS
    for script in ("chart.js", "motion.js"):
        assert "prefers-reduced-motion: reduce" in (ROOT / "assets" / script).read_text(encoding="utf-8")
