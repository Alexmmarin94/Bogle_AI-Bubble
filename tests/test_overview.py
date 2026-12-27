"""Regression tests for the portfolio viewer and the Bogle lesson."""

import base64
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from lab.glossary import lookup
from lab.lessons import fee_path
from lab.market import load_market
from lab.windows import PERIODS, preset_window
from streamlit.testing.v1 import AppTest


def overview():
    return AppTest.from_file("app/Home.py", default_timeout=30).run()


def plotted_paths(app):
    assert not app.exception and not app.error
    plot = app.get("plotly_chart")[0].proto
    figure = json.loads(plot.spec)
    layout = figure["layout"]
    assert layout["dragmode"] == "zoom"
    assert not layout["xaxis"]["fixedrange"] and not layout["yaxis"]["fixedrange"]
    assert json.loads(plot.config)["doubleClick"] == "reset"
    series = {}
    for trace in figure["data"]:
        values = trace["y"]
        if isinstance(values, dict):
            values = np.frombuffer(
                base64.b64decode(values["bdata"]), dtype=values["dtype"]
            )
        series[trace["name"]] = pd.Series(values, index=pd.to_datetime(trace["x"]))
    return pd.DataFrame(series)


def test_periods_only_crop_existing_wealth():
    app = overview()
    entire = plotted_paths(app)
    assert any("John C. Bogle" in x.proto.body for x in app.get("html"))
    for name in PERIODS[1:-1]:
        app.selectbox(key="history_period").select(name).run()
        start, end = preset_window(entire.index, name)
        pd.testing.assert_frame_equal(plotted_paths(app), entire.loc[start:end])
    assert end == load_market().prices.index[-1].date()
    app.selectbox(key="history_period").select("All").run()
    pd.testing.assert_frame_equal(plotted_paths(app), entire)


def test_custom_chart_keeps_pre_window_highs_and_tolerates_edge_dates():
    app = overview()
    app.radio(key="history_view").set_value("Drawdown").run()
    history = plotted_paths(app)
    app.selectbox(key="history_period").select("Custom").run()
    app.slider(key="history_range").set_value(
        (date(2020, 3, 21), date(2020, 3, 29))
    ).run()
    cropped = plotted_paths(app)
    pd.testing.assert_frame_equal(cropped, history.loc["2020-03-23":"2020-03-27"])
    assert (cropped.iloc[0] < -0.25).all()
    for name in ("Wealth gap", "Growth of $1", "Wealth"):
        app.radio(key="history_view").set_value(name).run()
        assert plotted_paths(app).index.equals(cropped.index)
    first = history.index[0].date()
    app.slider(key="history_range").set_value((first, first)).run()
    assert len(plotted_paths(app)) == 2


def test_fee_example_isolates_the_cost_of_compounding():
    lower = fee_path(30, 0.001)
    higher = fee_path(30, 0.01)
    assert lower[0] == higher[0] == 10000
    assert lower[1] - higher[1] == pytest.approx(95.4)
    assert lower[30] - higher[30] == pytest.approx(13251.99129241)
    assert np.all(np.diff(lower - higher) > 0)


def test_overview_opens_bogle_lesson_directly():
    app = overview()
    app.button(key="open_bogle").click().run()
    assert app.radio(key="lesson").value == "Bogle’s philosophy"
    assert any("USD 95.40" in c.value for c in app.caption)
    assert any("USD 62.40" in x.value for x in app.markdown)
    # AppTest needs an explicit page path for subsequent runs after st.switch_page.
    app.switch_page("pages/04_Learn_Glossary.py")
    app.slider(key="fee_rate").set_value(0.1).run()
    assert any("balances match" in c.value for c in app.caption)
    app.slider(key="fee_years").set_value(1).run()
    assert not app.exception and not app.warning
    assert lookup("filosofía bogle")[0][0].startswith("John C. Bogle")
