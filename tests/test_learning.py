from datetime import date

import numpy as np
import pytest
from lab.glossary import lookup
from lab.lessons import cash_example, confirmation_example, target_path
from lab.policy import BASE
from streamlit.testing.v1 import AppTest


def test_seven_sessions_include_most_recent_close():
    assert confirmation_example("YYNYNYY") == (5, True)
    assert confirmation_example("YYYYNYN") == (5, False)
    assert confirmation_example("YNYNYNY") == (4, False)


def test_weights_respect_step_limits_and_recover():
    both = target_path(True, True, 3)
    np.testing.assert_allclose(both[1], [0.54, 0.24, 0.22])
    np.testing.assert_allclose(both[:, 2], [0.20, 0.22, 0.24, 0.25, 0.23, 0.21, 0.20])
    np.testing.assert_allclose(both.sum(axis=1), 1)
    np.testing.assert_allclose(both[-1], BASE)
    tech = target_path(False, True, 5)
    np.testing.assert_allclose(tech[1], [0.545, 0.255, 0.2])
    np.testing.assert_allclose(tech[:, 2], 0.2)
    for stress in (True, False):
        for rotation in (True, False):
            for count in range(1, 6):
                path = target_path(stress, rotation, count)
                assert np.max(np.abs(np.diff(path, axis=0))) <= 0.02 + 1e-12
                np.testing.assert_allclose(path[-1], BASE)


def test_equal_twr_different_cash():
    a = cash_example(0.10, -0.10, 1000)
    b = cash_example(-0.10, 0.10, 1000)
    assert a == pytest.approx([1100, 2100, 1890, -110, -0.01])
    assert b == pytest.approx([900, 1900, 2090, 90, -0.01])
    assert cash_example(0.10, -0.10, 0)[2] == pytest.approx(
        cash_example(-0.10, 0.10, 0)[2]
    )


def test_lookup_keywords_aliases_and_filters():
    assert lookup("TWR")[0][0] == lookup("rentabilidad")[0][0]
    assert lookup("caída máxima") == lookup("caida maxima")
    assert lookup("CAÍDA MÁXIMA")[0][0].startswith("Drawdown")
    assert lookup("BND")[0][0].startswith("VTI")
    assert lookup("rebalanceo")[0][0] == "Rebalancing"
    assert not lookup("CAGR", "Trading and deposits")
    assert not lookup("unknown-word")
    assert len({name for name, _, _ in lookup()}) == len(lookup())


def page(name):
    app = AppTest.from_file("app/Home.py", default_timeout=30).run()
    return app.switch_page("pages/" + name + ".py").run()


def test_guide_steps_and_experiments():
    app = page("04_Learn_Glossary")
    assert app.radio(key="lesson").value == "Start here"
    app.radio(key="lesson").set_value("Rules lab").run()
    app.radio(key="pattern").set_value("Five hits before today").run()
    assert any("Inactive · 5 of 7" in obj.proto.body for obj in app.get("html"))
    app.selectbox(key="demo_signals").select("Tech only").run()
    assert app.dataframe[0].value.iloc[1].VTI == "54.5%"
    app.radio(key="lesson").set_value("Returns").run()
    app.slider(key="demo_deposit").set_value(0).run()
    assert app.dataframe[0].value.iloc[2, 1:].tolist() == ["$990", "$990"]
    app.radio(key="lesson").set_value("Glossary").run()
    app.text_input(key="learn_search").set_value("caida maxima").run()
    assert any("Drawdown / max drawdown" in obj.proto.body for obj in app.get("html"))
    app.selectbox(key="learn_topic").select("Portfolio basics").run()
    assert any("No matches" in msg.value for msg in app.info)
    app.radio(key="lesson").set_value("Method & data").run()
    assert any("A matched comparison" in obj.value for obj in app.markdown)
    assert not app.exception and not app.error


def test_quick_reference_preserves_backtest():
    app = page("03_Portfolio_Actions_Backtest")
    app.date_input(key="bt_start").set_value(date(2026, 4, 1)).run()
    app.radio[1].set_value("Gap vs fixed").run()
    app.button(key="open_dictionary").click().run()
    assert not app.exception and not app.error
    assert app.text_input(key="quick_search").label == "Search terms"
    assert app.date_input(key="bt_start").value == date(2026, 4, 1)
    assert app.radio[1].value == "Gap vs fixed"
