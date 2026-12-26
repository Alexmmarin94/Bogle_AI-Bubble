from streamlit.testing.v1 import AppTest


def test_routes_and_controls():
    app = AppTest.from_file("app/Home.py", default_timeout=30).run()
    assert not app.exception and not app.error
    app.radio[0].set_value("Wealth gap").run()
    assert not app.exception
    app.switch_page("pages/01_Daily_Snapshot.py").run()
    app.number_input[3].set_value(0.0).run()
    assert not app.exception and not app.error
    app.switch_page("pages/02_AI_Bubble_Diagnostics.py").run()
    assert not app.exception and not app.error
    app.switch_page("pages/03_Portfolio_Actions_Backtest.py").run()
    app.selectbox[0].select("Contributions only").run()
    assert not app.exception and not app.error
    app.button(key="run_sensitivity").click().run()
    assert not app.exception and len(app.dataframe) >= 4
    app.switch_page("pages/04_Learn_Glossary.py").run()
    assert not app.exception and not app.error
