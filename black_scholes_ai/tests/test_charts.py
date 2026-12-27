"""Charts must show what the engine says: surfaces, pins, playback frames, payoffs and the data sent to the browser."""
import base64
import json
import re
from datetime import date

import numpy as np
import pandas as pd
import plotly
import pytest

from components import charts, charts_3d, plot
from components.state import OptionInputs
from dashboards import analytics_ai as studio
from dashboards.greeks_lab import AGAINST, greek_table
from dashboards.option_pricing import value_table
from dashboards.payoff_simulator import payoff_table
from modules import black_scholes as bs
from modules import payoff as pay
from modules.greeks import GREEK_INFO, greeks


def option(**changes) -> OptionInputs:
    base = dict(spot=2475.0, strike=2500.0, days=90, sigma=0.22, r=0.065, q=0.01, option_type="call", spot_source="market", spot_date="24 Dec 2026", vol_source="hist60", vol_note="")
    return OptionInputs(**(base | changes))


# --- 3D surfaces ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["call", "put"])
@pytest.mark.parametrize("kind", studio.STAGES)
def test_surfaces_match_the_scalar_engine_point_by_point(kind, side):
    p = option(option_type=side)
    stage = studio.build_stage(kind, p, "vega", size=(7, 5))
    assert stage.z.shape == (5, 7)
    for i, y in enumerate(stage.y):
        for j, x in enumerate(stage.x):
            if kind == studio.PRICE:
                expected = bs.bs_price(x, p.strike, p.T, p.r, y / 100, p.q, side)
            elif kind == studio.TIME:
                expected = bs.bs_price(p.spot, p.strike, x / 365, p.r, y / 100, p.q, side)
            elif kind == studio.STRIKE:
                expected = bs.bs_price(y, x, p.T, p.r, p.sigma, p.q, side)
            else:
                expected = greeks(x, p.strike, p.T, p.r, y / 100, p.q, side)["vega"]
            assert stage.z[i, j] == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("kind", studio.STAGES)
def test_the_pin_marks_the_current_inputs(kind):
    p = option()
    stage = studio.build_stage(kind, p, "gamma")
    x, y, z = stage.point
    assert {studio.PRICE: (p.spot, 22.0), studio.TIME: (90.0, 22.0), studio.STRIKE: (p.strike, p.spot), studio.GREEK: (p.spot, 22.0)}[kind] == pytest.approx((x, y))
    assert z == pytest.approx(greeks(p.spot, p.strike, p.T, p.r, p.sigma, p.q)["gamma"] if kind == studio.GREEK else p.price())
    assert stage.x[0] <= x <= stage.x[-1] and stage.y[0] <= y <= stage.y[-1]


@pytest.mark.parametrize("changes", [dict(days=0), dict(sigma=0.0), dict(sigma=4.0), dict(spot=1.0834, strike=1.1), dict(spot=90000.0, strike=20000.0), dict(days=1825)])
@pytest.mark.parametrize("kind", studio.STAGES)
def test_extreme_inputs_still_draw_a_finite_surface_that_contains_the_pin(kind, changes):
    p = option(**changes)
    stage = studio.build_stage(kind, p, "theta")
    assert np.isfinite(stage.z).all()
    figure = charts_3d.surface(stage.x, stage.y, stage.z, xaxis=stage.xaxis, yaxis=stage.yaxis, zaxis=stage.zaxis, point=stage.point)
    low, high = figure.layout.scene.zaxis.range
    assert low <= min(stage.z.min(), stage.point[2]) and high > max(stage.z.max(), figure.data[1].z[0])


def test_playback_starts_today_and_ends_at_expiry():
    p = option()
    first, film = studio.build_playback(studio.PRICE, p, "delta")
    assert film["values"][0] == p.days and film["values"][-1] == 0.0
    assert (np.diff(film["values"]) < 0).all()
    assert film["z"].shape == (studio.PLAYBACK_FRAMES, *first.z.shape)
    assert film["z"][-1] == pytest.approx(np.maximum(first.x - p.strike, 0.0)[None, :].repeat(len(first.y), 0))
    assert film["point"][0] == pytest.approx(p.price()) and film["point"][-1] == pytest.approx(max(p.spot - p.strike, 0.0))


def test_greek_playback_stops_a_day_before_the_spike():
    _, film = studio.build_playback(studio.GREEK, option(), "gamma")
    assert film["values"][-1] == 1.0 and np.isfinite(film["z"]).all()


def test_surface_export_holds_every_grid_point():
    stage = studio.build_stage(studio.STRIKE, option(), size=(6, 4))
    table = studio.surface_table(stage)
    assert list(table.columns) == ["Strike", "Underlying price", "Premium"] and len(table) == 24
    row = table.iloc[9]
    assert row["Premium"] == pytest.approx(bs.bs_price(row["Underlying price"], row["Strike"], 90 / 365, 0.065, 0.22, 0.01))


# --- 2D curves ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("against", AGAINST)
@pytest.mark.parametrize("name", GREEK_INFO)
def test_greek_curves_match_the_scalar_greeks(name, against):
    p = option()
    table, _, current, _ = greek_table(name, against, p, points=9)
    assert table.iloc[0, 0] <= current <= table.iloc[-1, 0]
    for _, row in table.iterrows():
        moved = {"spot": dict(S=row.iloc[0]), "sigma": dict(sigma=row.iloc[0] / 100), "days": dict(T=row.iloc[0] / 365), "rate": dict(r=row.iloc[0] / 100)}[against]
        inputs = dict(S=p.spot, K=p.strike, T=p.T, r=p.r, sigma=p.sigma, q=p.q) | moved
        assert row["Call"] == pytest.approx(greeks(**inputs, option_type="call")[name], abs=1e-9)
        assert row["Put"] == pytest.approx(greeks(**inputs, option_type="put")[name], abs=1e-9)


@pytest.mark.parametrize("name, lines", [("gamma", 1), ("vega", 1), ("delta", 2), ("theta", 2), ("rho", 2)])
def test_one_line_where_call_and_put_agree(name, lines):
    p = option()
    table, label, current, _ = greek_table(name, "spot", p)
    figure = charts.greek_curve(table.iloc[:, 0].to_numpy(), table["Call"].to_numpy(), table["Put"].to_numpy(), name=name, xlabel=label, current=current, selected="put", revision="r")
    assert sum(trace.mode == "lines" for trace in figure.data) == lines


def test_value_table_ends_in_the_payoff():
    p = option()
    table = value_table(p)
    assert list(table.columns) == ["Underlying", "Today, 90 days left", "45 days left", "At expiry"]
    assert table["At expiry"].to_numpy() == pytest.approx(np.maximum(table["Underlying"] - p.strike, 0.0))
    assert np.interp(p.spot, table["Underlying"], table.iloc[:, 1]) == pytest.approx(p.price(), rel=1e-3)


@pytest.mark.parametrize("days, columns", [(0, 2), (1, 3), (2, 4)])
def test_value_table_drops_curves_that_no_longer_exist(days, columns):
    assert value_table(option(days=days)).shape[1] == columns


def test_payoff_table_scales_with_the_number_of_units():
    p = option()
    legs = pay.TEMPLATES["long_call"].legs(p.spot, [p.strike], lambda kind, k: p.price(kind))
    prices = np.array([2000.0, 2500.0, 3000.0])
    one, lot = payoff_table(legs, prices, p, p.T, 1), payoff_table(legs, prices, p, p.T, 75)
    assert lot["Profit at expiry"].to_numpy() == pytest.approx(75 * one["Profit at expiry"].to_numpy())
    assert list(lot.columns)[2] == "Profit with 90 days left"


def test_moving_averages_start_at_the_left_edge():
    idx = pd.bdate_range("2025-01-01", periods=400)
    full = pd.DataFrame({c: np.arange(400.0) + 50 for c in ("Open", "High", "Low", "Close", "Volume")}, index=idx)
    visible = full.tail(60)
    figure = charts.price_chart(full, visible, candles=False, averages=[200], volume=False, currency="INR", revision="r")
    assert np.isfinite(np.asarray(figure.data[1].y, dtype=float)).all()
    assert figure.data[1].y[-1] == pytest.approx(full["Close"].tail(200).mean())


def test_weekends_are_hidden_only_for_markets_that_close():
    assert charts._closed_days(pd.bdate_range("2026-01-01", periods=10))
    assert not charts._closed_days(pd.date_range("2026-01-01", periods=10))


# --- What the browser receives --------------------------------------------------------------------------------

def unpack(spec):
    grid = np.frombuffer(base64.b64decode(spec["bdata"]), dtype={"f4": "<f4", "f8": "<f8"}[spec["dtype"]])
    return grid.reshape([int(n) for n in spec["shape"].split(", ")])


def capture(monkeypatch, figure, **options):
    sent = {}
    monkeypatch.setattr(plot, "_mount", lambda data, key: sent.update(data, key=key))
    monkeypatch.setattr(plot, "plotlyjs_url", lambda: "app/static/vendor/plotly.js")
    plot.show(figure, "chart", title="Title", alt="Description", filename="file", **options)
    return sent


def test_surface_data_reaches_the_browser_unchanged(monkeypatch):
    stage = studio.build_stage(studio.PRICE, option())
    figure = charts_3d.surface(stage.x, stage.y, stage.z, xaxis=stage.xaxis, yaxis=stage.yaxis, zaxis=stage.zaxis, point=stage.point)
    sent = capture(monkeypatch, figure, source="Theory")
    drawn = json.loads(sent["figure"])
    assert unpack(drawn["data"][0]["z"]) == pytest.approx(stage.z)
    assert sent["info"]["is3d"] and sent["info"]["source"] == "Theory" and sent["info"]["height"] == 600
    assert "height" not in drawn["layout"]


def test_playback_frames_reach_the_browser(monkeypatch):
    stage, film = studio.build_playback(studio.PRICE, option(), "delta")
    figure = charts_3d.surface(stage.x, stage.y, stage.z, xaxis=stage.xaxis, yaxis=stage.yaxis, zaxis=stage.zaxis, point=stage.point)
    sent = capture(monkeypatch, figure, playback=film | {"lift": 10.0})["playback"]
    assert len(sent["z"]) == studio.PLAYBACK_FRAMES and unpack(sent["z"][3]) == pytest.approx(film["z"][3], rel=1e-6)
    json.dumps(sent)


def test_the_page_has_every_part_the_script_looks_for():
    script = (plot.ROOT / "assets" / "chart.js").read_text(encoding="utf-8")
    wanted = set(re.findall(r"""querySelector\("\.(qc[\w-]*)"\)""", script))
    assert {"qc", "qc-plot", "qc-lock", "qc-close"} <= wanted
    assert all(re.search(rf'class="{name}"', plot.HTML) for name in wanted)


def test_the_legend_keeps_a_fixed_distance_from_the_labels():
    """The browser places the legend by pixels, so labels and legend cannot run into each other on a small screen."""
    x = np.linspace(60, 140, 41)
    figure = charts.payoff_chart(x, x - 100, x - 99, "Today", spot=100, strikes=[95, 110], break_evens=[100], revision="r")
    rows = [note.yshift for note in figure.layout.annotations]
    assert rows == [0, 0, charts.LABEL_ROW] and all(note.y == 1 for note in figure.layout.annotations)
    assert figure.layout.meta["legendGap"] > max(rows) + charts.LABEL_ROW - 1


def test_the_chart_library_is_the_one_python_uses():
    url = plot.plotlyjs_url()
    copied = plot.VENDOR_DIR / url.rsplit("/", 1)[1]
    assert plotly.__version__ in url
    assert copied.stat().st_size == (plot.Path(plotly.__file__).parent / "package_data" / "plotly.min.js").stat().st_size


def test_a_read_only_disk_switches_to_the_native_chart(monkeypatch, tmp_path):
    drawn = []
    monkeypatch.setattr(plot, "VENDOR_DIR", tmp_path / "missing")
    monkeypatch.setattr(plot.shutil, "copyfile", lambda *a: (_ for _ in ()).throw(PermissionError("read-only")))
    monkeypatch.setattr(plot.st, "plotly_chart", lambda figure, **options: drawn.append(options))
    plot.plotlyjs_url.clear()
    try:
        plot.show(charts.return_distribution(pd.Series(np.linspace(-0.02, 0.02, 60)), "r"), "k", title="T", alt="A", filename="f")
    finally:
        plot.plotlyjs_url.clear()
    assert len(drawn) == 1 and drawn[0]["config"]["toImageButtonOptions"]["filename"] == "f"


def test_expiry_is_counted_from_today():
    assert (option(days=30).expiry - date.today()).days == 30 and option(days=73).T == pytest.approx(0.2)
