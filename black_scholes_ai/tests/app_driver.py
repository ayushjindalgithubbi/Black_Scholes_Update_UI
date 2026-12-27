"""Drives the real app through Streamlit's headless runner, in the words a user would use."""
from __future__ import annotations

import html
import json
import pathlib
import re

from streamlit.testing.v1 import AppTest

APP = str(pathlib.Path(__file__).resolve().parents[1] / "app.py")
OVERVIEW, PRICING, PAYOFF = "Market Overview", "Black–Scholes Pricing", "Payoff Simulator"
GREEKS, ANALYTICS = "Greeks & Volatility Lab", "3D Analytics & AI Research"
PAGES = [OVERVIEW, PRICING, PAYOFF, GREEKS, ANALYTICS]
ONLINE, DEMO = "Online · Yahoo Finance", "Offline demo · simulated data"


class App:
    def __init__(self, page: str | None = None, mode: str | None = None, url: dict[str, str] | None = None):
        """Open the app. `url` holds query parameters, as in ?page=pricing&symbol=AAPL."""
        self.at = AppTest.from_file(APP, default_timeout=180)
        for name, value in (url or {}).items():
            self.at.query_params[name] = value
        self.at.run()
        self._after()
        if mode:
            self.mode(mode)
        if page:
            self.go(page)

    # --- Actions ---------------------------------------------------------------------------------------
    def _after(self) -> "App":
        assert not self.at.exception, [e.value for e in self.at.exception]
        return self

    def go(self, page: str) -> "App":
        next(r for r in self.at.sidebar.radio if r.label == "Navigate").set_value(page).run()
        return self._after()

    def mode(self, mode: str) -> "App":
        next(r for r in self.at.sidebar.radio if r.label == "Data mode").set_value(mode).run()
        return self._after()

    def click(self, key: str) -> "App":
        self.at.button(key=key).click().run()
        return self._after()

    def pick(self, key: str, value) -> "App":
        """Choose in a segmented control or a pill group."""
        next(g for g in self.at.get("button_group") if g.key == key).set_value(value).run()
        return self._after()

    def set(self, kind: str, key: str, value) -> "App":
        """Set a number_input, slider, selectbox, date_input, toggle or text_input."""
        getattr(self.at, kind)(key=key).set_value(value).run()
        return self._after()

    def find(self, query: str) -> "App":
        if not any(t.key == "search_query" for t in self.at.text_input):
            self.click("open_finder")
        return self.set("text_input", "search_query", query)

    def choose(self, query: str, symbol: str) -> "App":
        return self.find(query).click(f"pick_hit_{symbol}")

    # --- What is on the page -----------------------------------------------------------------------------
    @property
    def params(self) -> dict:
        return self.at.session_state["option_params"]

    @property
    def text(self) -> str:
        """Everything a reader sees: Markdown, notices, HTML blocks and button labels, without tags."""
        at = self.at
        raw = [m.value for m in at.markdown] + [n.value for kind in (at.warning, at.info, at.error) for n in kind]
        raw += [block.proto.body for block in at.get("html") if "<style>" not in block.proto.body] + [b.label for b in at.button]
        return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", " ".join(raw))))

    @property
    def rows(self) -> list[str]:
        """Symbols offered by the finder, in order."""
        return [b.key.split("_", 2)[2] for b in self.at.button if (b.key or "").startswith("pick_")]

    @property
    def charts(self) -> list[dict]:
        found = [json.loads(c.proto.json) for c in self.at.get("bidi_component") if c.proto.component_name == "quant_chart"]
        return [chart | {"figure": json.loads(chart["figure"])} for chart in found]
