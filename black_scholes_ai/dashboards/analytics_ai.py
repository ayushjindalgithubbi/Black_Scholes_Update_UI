"""3D Analytics & AI Research: pricing and Greek surfaces, and an assistant that explains verified results."""
from __future__ import annotations

import html
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from components import layout, plot, state
from components.charts_3d import Axis, pin_lift, surface
from components.context import MarketContext
from components.controls import option_sliders, reset_to_market
from components.metrics import number, price_digits
from components.settings import anthropic_api_key, anthropic_model
from components.state import OptionInputs
from modules import ai_agent
from modules import sensitivity as sens
from modules import vectorized as vec
from modules.greeks import GREEK_INFO, format_greek, greeks

PRICE, TIME, STRIKE, GREEK = "Price and volatility", "Time and volatility", "Strike and price", "Greeks"
STAGES = [PRICE, TIME, STRIKE, GREEK]
READING = {
    PRICE: "Along the price axis you see the familiar call or put curve. Moving towards higher volatility lifts it most near the strike, where the outcome is least certain.",
    TIME: "Premium grows with both time and volatility, because each gives the price more room to move. The front edge, near zero days, is where time value disappears.",
    STRIKE: "Each line across the strike axis is an option chain at one underlying price. The ridge where the surface starts to rise follows strike equal to price.",
    GREEK: "The same option seen through one sensitivity. Lower volatility and shorter time concentrate the action around the strike.",
}
RESOLUTION = {"Standard": (56, 46), "Fine": (90, 72)}
PLAYBACK_GRID, PLAYBACK_FRAMES = (44, 36), 26
USER, ASSISTANT = ":material/person:", ":material/function:"


def render(market: MarketContext) -> None:
    layout.page_header("3D Analytics & AI Research", "Explore the pricing model as a surface, then ask what you are looking at.")
    layout.instrument_strip(market)
    _studio(market)
    _assistant(market)


# --- Surface studio -----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Stage:
    """Everything needed to draw one surface: its axes, its grid and where the current inputs sit on it."""
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    xaxis: Axis
    yaxis: Axis
    zaxis: Axis
    point: tuple[float, float, float]
    camera: tuple[float, float, float]


def _axis_ranges(p: OptionInputs, size: tuple[int, int]) -> dict[str, np.ndarray]:
    columns, rows = size
    near, far = min(p.spot, p.strike), max(p.spot, p.strike)
    vol = p.sigma * 100
    return {"spot": np.linspace(near * 0.65, far * 1.35, columns), "strike": np.linspace(near * 0.7, far * 1.3, columns),
            "vol": np.linspace(max(min(vol * 0.35, 10.0), 1.0), max(vol * 1.9, 30.0), rows),
            "days": np.linspace(0.0, max(p.days * 1.6, 60.0), columns), "spot_rows": np.linspace(near * 0.65, far * 1.35, rows)}


def build_stage(kind: str, p: OptionInputs, greek: str = "delta", size: tuple[int, int] = RESOLUTION["Standard"], days_left: float | None = None) -> Stage:
    """Compute one surface. `days_left` overrides time to expiry for playback, and does not apply to the time surface."""
    axes, T = _axis_ranges(p, size), (p.days if days_left is None else days_left) / 365.0
    whole = ",.0f" if p.spot >= 1000 else None
    price_axis, vol_axis = Axis("Underlying price", ",.2f", ticks=whole), Axis("Volatility", ".1f", "%")
    premium = Axis("Premium", ",.2f", ticks=whole if p.price() >= 100 else None)
    here = float(vec.price(p.spot, p.strike, T, p.r, p.sigma, p.q, p.option_type))
    side = 1.0 if p.option_type == "call" else -1.0      # look at the surface from the side where it slopes towards the reader
    if kind == TIME:
        x, y = axes["days"], axes["vol"]
        z = sens.time_vol_grid(p.spot, p.strike, p.r, p.q, p.option_type, x / 365.0, y / 100.0)
        return Stage(x, y, z, Axis("Days to expiry", ",.0f"), vol_axis, premium, (float(p.days), p.sigma * 100, p.price()), (-1.2, -1.45, 0.7))
    if kind == STRIKE:
        x, y = axes["strike"], axes["spot_rows"]
        z = sens.strike_price_grid(T, p.r, p.sigma, p.q, p.option_type, y, x)
        return Stage(x, y, z, Axis("Strike", ",.2f", ticks=whole), price_axis, premium, (p.strike, p.spot, here), (1.2 * side, -1.45, 0.75))
    x, y = axes["spot"], axes["vol"]
    if kind == GREEK:
        z = sens.greek_grid(greek, p.strike, T, p.r, p.sigma, p.q, p.option_type, x, y / 100.0)
        value = float(vec.greek(greek, p.spot, p.strike, T, p.r, p.sigma, p.q, p.option_type))
        return Stage(x, y, z, price_axis, vol_axis, Axis(greek.capitalize(), ".4~g", ticks="~g"), (p.spot, p.sigma * 100, value), (-1.1, -1.52, 0.75))
    z = sens.price_grid(p.strike, T, p.r, p.sigma, p.q, p.option_type, x, y / 100.0)
    return Stage(x, y, z, price_axis, vol_axis, premium, (p.spot, p.sigma * 100, here), (-1.15 * side, -1.5, 0.72))


def build_playback(kind: str, p: OptionInputs, greek: str) -> tuple[Stage, dict]:
    """The surface at today's time to expiry, plus the frames that run it down to the last day."""
    # Bend the steps so frames sit closer together near expiry, where the surface changes fastest.
    days = p.days * (1.0 - np.linspace(0.0, 1.0, PLAYBACK_FRAMES)) ** 1.6
    if kind == GREEK:
        days = np.maximum(days, 1.0)     # Greeks become steps and spikes at the instant of expiry, so stop one day short
    stages = [build_stage(kind, p, greek, PLAYBACK_GRID, float(d)) for d in days]
    film = {"label": "Days to expiry", "unit": ("day left", "days left"), "values": days, "z": np.stack([s.z for s in stages]), "point": [s.point[2] for s in stages]}
    return stages[0], film


def surface_table(stage: Stage) -> pd.DataFrame:
    X, Y = np.meshgrid(stage.x, stage.y)
    return pd.DataFrame({stage.xaxis.title: X.ravel(), stage.yaxis.title: Y.ravel(), stage.zaxis.title: stage.z.ravel()})


def _readout(p: OptionInputs) -> None:
    """The exact figures behind the pin, updating as the sliders move."""
    values = greeks(p.spot, p.strike, p.T, p.r, p.sigma, p.q, p.option_type)
    rows = "".join(f'<li><span><em class="q-sym">{GREEK_INFO[name].symbol}</em>{name.capitalize()}</span>'
                   f'<strong>{number(value, len(format_greek(value).partition(".")[2]), key=f"s3:{name}")}</strong></li>' for name, value in values.items())
    st.html(f'<ul class="q-live"><li class="q-live-main"><span>{p.option_type.capitalize()} premium</span><strong>{number(p.price(), price_digits(p.spot), key="s3:premium")}</strong></li>{rows}</ul>')


@st.fragment
def _studio(market: MarketContext) -> None:
    state.refresh_if_needed()
    left, right = st.columns([0.27, 0.73])
    with left, layout.panel("studio_inputs"):
        layout.section("Inputs")
        option_sliders(market, "s3", ("spot", "strike", "sigma_pct", "days", "rate", "div"))
        _readout(state.inputs(market))
        reset_to_market(market, "s3_reset")
    p = state.inputs(market)
    with right, layout.panel("studio"):
        kind = st.segmented_control("Surface", STAGES, required=True, label_visibility="collapsed", **state.keep("s3_stage", PRICE))
        with layout.toolbar("studio"):
            greek = st.segmented_control("Greek", list(GREEK_INFO), required=True, wrap=True, **state.keep("s3_greek", "gamma"),
                                         format_func=lambda g: f"{GREEK_INFO[g].symbol} {g.capitalize()}") if kind == GREEK else "delta"
            playing = st.toggle("Time playback", **state.keep("s3_play", False), disabled=kind == TIME or p.days < 2,
                                help="Adds a play button that runs the surface down to expiry. The time surface already shows every date at once.")
            with st.popover("Surface settings", icon=":material/tune:"):
                size = RESOLUTION[st.radio("Resolution", list(RESOLUTION), horizontal=True, **state.keep("s3_resolution", "Standard"))]
                contours = st.toggle("Grid and floor contours", **state.keep("s3_contours", True))
        film = None
        if playing and kind != TIME and p.days >= 2:
            stage, film = build_playback(kind, p, greek)
        else:
            stage = build_stage(kind, p, greek, size)
        z_range = (float(film["z"].min()), float(film["z"].max())) if film else None
        fig = surface(stage.x, stage.y, stage.z, xaxis=stage.xaxis, yaxis=stage.yaxis, zaxis=stage.zaxis, point=stage.point, z_range=z_range,
                      pin_top=max(film["point"]) if film else None, contours=contours,
                      camera=stage.camera, height=600)
        fig.update_layout(uirevision=f"{kind}-{p.option_type}", scene_uirevision=f"{kind}-{p.option_type}")
        if film:
            film["lift"] = pin_lift(z_range)
        name = greek.capitalize() if kind == GREEK else "Premium"
        plot.show(fig, "s3_chart", title=f"{name}: {kind.lower()}" if kind != GREEK else f"{name} surface", subtitle=p.summary, source="Black-Scholes-Merton theoretical values",
                  playback=film, filename=f"{market.file_stem}_{(greek if kind == GREEK else kind).lower().replace(' ', '_')}_surface",
                  alt=f"3D surface of the {p.option_type} {name.lower()} over {stage.xaxis.title.lower()} and {stage.yaxis.title.lower()}.")
        layout.footnote(f"{READING[kind]} The gold pin marks your current inputs.")
        plot.csv_button(surface_table(stage), f"{market.file_stem}_surface.csv", key="s3_csv", label="Download grid as CSV")


# --- Research assistant ---------------------------------------------------------------------------------------

def _ask(question: str) -> None:
    st.session_state.pending_question = question


def _safe(text: str) -> str:
    """Dollar signs would start a formula in Streamlit's Markdown. Negative numbers get the same minus sign as the rest of the page."""
    return re.sub(r"(?<![\w.])-(?=\d)", "\u2212", text.replace("$", r"\$"))


@st.fragment
def _assistant(market: MarketContext) -> None:
    p = state.inputs(market)
    api_key = anthropic_api_key()
    chat: list[dict] = st.session_state.setdefault("chat", [])
    with layout.panel("assistant"):
        layout.section("Research assistant", "Every number in an answer comes from the pricing engine. The assistant explains results and never calculates.")
        for message in chat:
            _bubble(message)
        slot = st.container()
        with st.container(key="chat_suggestions"):
            for i, question in enumerate(ai_agent.SUGGESTED_QUESTIONS):
                st.button(question, key=f"ask_{i}", on_click=_ask, args=(question,), size="small")
        typed = st.chat_input("Ask about this option", key="chat_box", max_chars=600)
        question = typed or st.session_state.pop("pending_question", None)
        if question:
            with slot:
                _answer(question, p, chat, api_key)
            st.rerun(scope="fragment")
        layout.footnote("Educational explanations of model output, not investment advice.")
        if chat:
            st.button("Clear conversation", key="chat_clear", type="tertiary", icon=":material/delete_sweep:", on_click=chat.clear)


def _answer(question: str, p: OptionInputs, chat: list[dict], api_key: str | None) -> None:
    _bubble({"role": "user", "text": question})
    history = [(m["role"], m["text"]) for m in chat]
    with st.chat_message("assistant", avatar=ASSISTANT), st.spinner("Reading the engine's results" if not api_key else "Claude is reading the engine's results"):
        results = ai_agent.engine_results(p.spot, p.strike, p.T, p.r, p.sigma, p.q, p.option_type)
        reply = ai_agent.respond(question, results, api_key=api_key, model=anthropic_model(), history=history)
    chat.append({"role": "user", "text": question})
    chat.append({"role": "assistant", "text": reply.text, "basis": p.summary, "note": reply.note,
                 "origin": "Written by Claude, numbers checked" if reply.mode == "llm" else "Engine summary"})


def _bubble(message: dict) -> None:
    user = message["role"] == "user"
    with st.chat_message(message["role"], avatar=USER if user else ASSISTANT):
        st.markdown(_safe(message["text"]))
        if not user:
            note = f"{message['note']} " if message.get("note") else ""
            st.markdown(f'<p class="q-basis">{html.escape(note)}{html.escape(message["origin"])}, based on {html.escape(message["basis"])}</p>', unsafe_allow_html=True)
