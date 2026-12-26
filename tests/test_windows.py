from datetime import date

import numpy as np
import pandas as pd
import pytest
from lab.backtest import (
    NO_SALES,
    REBALANCE,
    SPLIT,
    Plan,
    coincident,
    compare,
    scenario_paths,
)
from lab.market import ASSETS, load_market
from lab.policy import BASE, COMBINED, FIXED, STRESS, WORLD
from lab.windows import PERIODS, preset_window, trading_window
from streamlit.testing.v1 import AppTest


@pytest.fixture(scope="module")
def prices():
    return load_market().prices.loc[:"2026-12-24"]


def test_preset_anchors_are_trading_closes(prices):
    end = date(2026, 12, 24)
    assert preset_window(prices.index, "3M") == (date(2026, 9, 24), end)
    assert preset_window(prices.index, "6M") == (date(2026, 6, 24), end)
    for name in PERIODS[:-1]:
        a, b = preset_window(prices.index, name)
        assert a < b and b == end and pd.Timestamp(a) in prices.index


def test_inclusive_and_missing_closes(prices):
    for end in ("2026-12-24", "2026-12-25", "2026-12-27"):
        assert trading_window(prices.index, "2026-04-01", end) == (
            date(2026, 4, 1),
            date(2026, 12, 24),
        )
    assert trading_window(prices.index, "2026-12-25", "2026-12-27") == (
        date(2026, 12, 23),
        date(2026, 12, 24),
    )
    assert trading_window(prices.index, "2026-04-01", "2026-12-22")[1] == date(
        2026, 12, 22
    )
    with pytest.raises(ValueError):
        trading_window(prices.index, "2026-04-02", "2026-04-01")


@pytest.mark.parametrize("sales", [True, False])
def test_six_paths_same_deposits_and_independent_execution(prices, sales):
    plan = Plan(sales=sales)
    args = {"start": "2026-04-01", "end": "2026-12-24"}
    runs, ledgers = compare(prices, plan, **args)
    paths = scenario_paths(prices, runs, ledgers, plan)
    other = NO_SALES if sales else REBALANCE
    assert set(paths) == {FIXED, STRESS, COMBINED, WORLD, SPLIT, other}
    assert all(r.flow.equals(runs[FIXED].flow) for r in paths.values())
    assert len(paths[FIXED]) == 186
    assert paths[FIXED].flow.sum() == 5500
    assert paths[SPLIT].sold.sum() == 0
    assert paths[NO_SALES if sales else COMBINED].sold.sum() == 0
    other_runs, _ = compare(prices, Plan(sales=not sales), **args)
    pd.testing.assert_frame_equal(paths[other], other_runs[COMBINED])
    # Independent buy-and-hold reconstruction of the fixed contribution split.
    px = prices.loc[paths[SPLIT].index, list(ASSETS)]
    inflows = paths[SPLIT].flow / (1 + plan.bps / 10000)
    shares = (1 / px).mul(inflows, axis=0).mul(BASE, axis=1).cumsum()
    np.testing.assert_allclose(
        (shares * px).sum(axis=1), paths[SPLIT].wealth, atol=1.0e-7
    )
    assert [FIXED, STRESS] in coincident({k: v.wealth for k, v in runs.items()})


def test_coincident_checks_whole_path_not_endpoints():
    x = pd.Series([100.0, 90.0, 101.0])
    y = pd.Series([100.0, 90.001, 101.0])
    assert coincident({"a": x, "b": x.copy(), "c": y}) == [["a", "b"]]


def test_calendar_slider_sync_and_preset_switches():
    app = AppTest.from_file("app/Home.py", default_timeout=30).run()
    app.switch_page("pages/03_Portfolio_Actions_Backtest.py").run()
    latest = load_market().prices.index[-1].date()
    for period in ("3M", "6M", "All", "1W", "YTD"):
        app.radio(key="bt_period").set_value(period).run()
        assert not app.exception and not app.warning
        assert app.date_input(key="bt_end").value == latest
        assert app.slider(key="bt_span").value[-1] == latest
    app.date_input(key="bt_start").set_value(date(2026, 4, 1)).run()
    app.date_input(key="bt_end").set_value(date(2026, 12, 24)).run()
    assert not app.exception and not app.error
    assert len(app.multiselect[0].value) == 6
    assert app.radio[1].value == "Return (TWR)"
    assert any(
        "1 of 18 reviews" in c.value and "USD vs fixed" in c.value for c in app.caption
    )
    for view in ("Wealth", "Gap vs fixed", "Return (TWR)"):
        app.radio[1].set_value(view).run()
        assert not app.exception and not app.error
        assert len(app.multiselect[0].value) == 6
    assert app.radio(key="bt_period").value == "Custom"
    assert any("186 common sessions" in c.value for c in app.caption)
    assert any("Fixed mix  =  Stress only" in c.value for c in app.caption)
    app.slider(key="bt_span").set_value((date(2026, 4, 1), date(2026, 12, 22))).run()
    assert app.date_input(key="bt_end").value == date(2026, 12, 22)
    assert any("184 common sessions" in c.value for c in app.caption)
    app.date_input(key="bt_end").set_value(latest + pd.Timedelta(days=2)).run()
    assert app.date_input(key="bt_end").value == latest
    assert not app.exception and not app.warning
