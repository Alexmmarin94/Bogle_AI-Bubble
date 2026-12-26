import numpy as np
import pandas as pd
import pytest
from lab.backtest import Plan, compare, execute, paired_interval, simulate, summarize
from lab.market import ASSETS, load_market
from lab.policy import BASE, COMBINED, FIXED, STRESS


def simple_path(levels):
    idx = pd.date_range("2020-01-01", periods=len(levels))
    df = pd.DataFrame({k: levels for k in ASSETS}, index=idx)
    l = pd.DataFrame([BASE] * len(idx), index=idx, columns=ASSETS)
    l["observed"] = idx - pd.Timedelta(days=1)
    return df, l


def test_pure_cash_flows_and_opening_deposit():
    p, l = simple_path([5, 5, 5])
    x = simulate(p, l, Plan(1000, 250, 0))
    np.testing.assert_allclose(x.wealth, [1250, 1500, 1750])
    np.testing.assert_allclose(x["index"], 1.0)
    assert np.isnan(summarize(x)["CAGR"])


def test_cash_flow_does_not_hide_loss():
    p, l = simple_path([10, 8, 10])
    x = simulate(p, l, Plan(1000, 5000, 0))
    assert x.wealth.iloc[1] > x.wealth.iloc[0]
    assert summarize(x)["Max drawdown"] == pytest.approx(-0.20)
    assert summarize(x)["Recovered"] == "2020-01-03"


def test_fee_on_deposit_is_diluted_by_existing_units():
    p, l = simple_path([100, 100])
    x = simulate(p, l, Plan(1000, 100, 100, False))
    np.testing.assert_allclose(x.wealth, [1100 / 1.01, 1200 / 1.01])
    assert x["return"].iloc[1] == pytest.approx(
        -(100 - 100 / 1.01) / (1100 / 1.01 + 100)
    )


@pytest.mark.parametrize("allow_sales", [True, False])
@pytest.mark.parametrize("deposit", [0, 10, 750, 5000])
def test_costs_and_conservation(allow_sales, deposit):
    old = np.array([990.0, 9.0, 1.0])
    w = np.array(BASE)
    after, cost, sold = execute(old, w, deposit, 0.01, allow_sales)
    assert after.sum() + cost == pytest.approx(old.sum() + deposit)
    assert cost == pytest.approx(abs(after - old).sum() * 0.01)
    assert sold == pytest.approx(np.maximum(old - after, 0).sum())
    if allow_sales:
        np.testing.assert_allclose(after / after.sum(), w)
    else:
        assert sold == 0 and (after >= old).all()


def test_deposit_correctly_targets_post_flow_dollars():
    after, _, sold = execute(
        np.array([560.0, 240.0, 199.0]), np.array(BASE), 1, 0.0, False
    )
    np.testing.assert_allclose(after, [560, 240, 200])
    assert not sold


@pytest.mark.parametrize("sales", [True, False])
def test_paths_have_matched_deposits_and_finite_returns(sales):
    runs, ledgers = compare(load_market().prices, Plan(sales=sales))
    for k, v in runs.items():
        assert runs[FIXED].flow.equals(v.flow)
        assert np.isfinite(v.to_numpy()).all()
        assert (v.drawdown <= 0).all()
        if not sales:
            assert v.sold.sum() == 0
    if sales:
        dates = ledgers[COMBINED].index
        np.testing.assert_allclose(
            runs[COMBINED].loc[dates, list(ASSETS)],
            ledgers[COMBINED][list(ASSETS)],
            atol=1e-9,
        )
    assert paired_interval(runs[FIXED], runs[FIXED]) == (0, 0, 0)
    assert paired_interval(runs[STRESS], runs[FIXED]) == paired_interval(
        runs[STRESS], runs[FIXED]
    )


def test_reject_same_day_signals_and_non_unit_targets():
    p, l = simple_path([10, 11, 12])
    with pytest.raises(ValueError):
        simulate(p, l.assign(observed=l.index), Plan())
    with pytest.raises(ValueError):
        simulate(p, l.assign(VTI=0.9), Plan())


def test_start_between_reviews_does_not_create_spurious_contribution():
    runs, _ = compare(load_market().prices, start="2020-03-04", end="2020-03-10")
    for run in runs.values():
        assert run.flow.sum() == 1000
        assert paired_interval(run, run) is None


def test_ex_post_control_never_mutates_live_weights():
    from lab.backtest import average_mix_check

    p, l = simple_path([5, 6, 9, 10])
    l.loc[l.index[2:], list(ASSETS)] = [0.52, 0.23, 0.25]
    before = l.copy()
    mean, path = average_mix_check(p, l, Plan())
    pd.testing.assert_frame_equal(l, before)
    np.testing.assert_allclose(mean, [0.54, 0.235, 0.225])
    np.testing.assert_allclose(path[list(ASSETS)].values, np.tile(mean, (len(path), 1)))
