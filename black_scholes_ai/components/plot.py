"""Puts Plotly figures on the page.

`show` mounts assets/chart.js, which updates one chart in place instead of rebuilding it. The Plotly.js file comes from
the installed `plotly` package, so the browser always runs the version Python built the figure for, nothing is fetched
from a CDN, and offline mode stays offline.

If that file cannot be published (a read-only disk, for example), or CHART_RENDERER=native is set, figures fall back to
st.plotly_chart. Everything still works, without the smooth updates.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import plotly
import plotly.graph_objects as go
import streamlit as st

from .settings import chart_renderer

ROOT = Path(__file__).resolve().parents[1]
VENDOR_DIR = ROOT / "static" / "vendor"
HTML = ('<div class="qc"><div class="qc-head"><div class="qc-title"></div><button type="button" class="qc-close">Close</button></div>'
        '<div class="qc-stage"><div class="qc-plot"></div><button type="button" class="qc-lock" hidden><span>Tap to rotate</span></button></div>'
        '<div class="qc-wait" aria-hidden="true"></div><p class="qc-message" role="alert" hidden></p></div>')


@st.cache_resource(show_spinner=False)
def plotlyjs_url() -> str | None:
    """Copy Plotly.js out of the installed package into the folder Streamlit serves. None when that is impossible."""
    name = f"plotly-{plotly.__version__}.min.js"
    target = VENDOR_DIR / name
    source = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    try:
        if not target.exists() or target.stat().st_size != source.stat().st_size:
            VENDOR_DIR.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(f".{os.getpid()}.part")
            shutil.copyfile(source, partial)
            partial.replace(target)          # atomic, so a browser never reads half a file
        return f"app/static/vendor/{name}"
    except OSError:
        return None


_mount = st.components.v2.component("quant_chart", html=HTML, js=(ROOT / "assets" / "chart.js").read_text(encoding="utf-8"),
                                    isolate_styles=False)


def show(fig: go.Figure, key: str, *, title: str, alt: str, filename: str, subtitle: str = "", source: str = "",
         morph: bool = True, playback: dict | None = None) -> None:
    """Draw `fig`.

    key       stable per chart position, so the browser keeps the same chart between runs
    title     used in full screen and in the PNG; the page shows its own heading
    alt       one sentence for screen readers
    source    data provenance, printed on the PNG so simulated charts stay labelled after they leave the app
    morph     animate from the previous figure; pass False for time series, whose points change identity
    playback  {"label", "unit": (singular, plural), "values": [...], "z": array[frame, row, col], "point": [...], "lift": pin height} for a scrubber
    """
    height = int(fig.layout.height or 400)
    is_3d = any(trace.type in ("surface", "scatter3d") for trace in fig.data)
    url = plotlyjs_url() if chart_renderer() == "smooth" else None
    if url is None:
        st.plotly_chart(fig, key=key, theme=None, alt=alt,
                        config={"displaylogo": False, "showSendToCloud": False,
                                "toImageButtonOptions": {"format": "png", "scale": 2, "filename": filename}})
        return
    info = {"title": title, "subtitle": subtitle, "source": source, "alt": alt, "filename": filename, "height": height,
            "is3d": is_3d}
    figure = fig.to_plotly_json()
    figure["layout"].pop("height", None)      # the container sets the height, so full screen can change it
    payload = {"src": url, "figure": json.dumps(figure, cls=plotly.utils.PlotlyJSONEncoder), "info": info, "morph": morph}
    if playback is not None:
        payload["playback"] = _encode_playback(playback)
    _mount(data=payload, key=key)


def _encode_playback(playback: dict) -> dict:
    """Frames in single precision, which halves the message size and is far finer than a screen can show."""
    z = np.asarray(playback["z"], dtype=float)
    return {"label": playback["label"], "unit": list(playback["unit"]), "values": [float(v) for v in playback["values"]],
            "z": [_pack(frame) for frame in z], "lift": float(playback["lift"]), "point": [float(v) for v in playback["point"]]}


def _pack(grid: np.ndarray) -> dict:
    """The compact form plotly.py uses for numeric arrays."""
    data = np.ascontiguousarray(grid, dtype="<f4")
    return {"dtype": "f4", "bdata": base64.b64encode(data.tobytes()).decode("ascii"),
            "shape": ", ".join(str(n) for n in data.shape)}


def csv_button(frame: pd.DataFrame, filename: str, key: str, label: str = "Download CSV") -> None:
    """CSV export that does not rerun the page. The file is built only when it is clicked."""
    st.download_button(label, data=lambda: frame.to_csv(index=False).encode("utf-8"), file_name=filename, mime="text/csv",
                       key=key, on_click="ignore", type="tertiary", icon=":material/download:")
