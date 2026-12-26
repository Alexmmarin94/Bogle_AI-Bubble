from itertools import product

import numpy as np
import pandas as pd
import pytest
from lab.market import ASSETS, ROOT, UNIVERSE, load_market, validate
from lab.policy import (
    BASE,
    STEP,
    STRESS,
    Policy,
    advance,
    confirmed,
    decisions,
    features,
    schedule,
)


def test_persistence_requires_latest_and_five():
    assert not confirmed(pd.Series([True] * 6 + [False])).iloc[-1]
    assert not confirmed(pd.Series([True] * 3 + [False] * 3 + [True])).iloc[-1]
    assert confirmed(pd.Series([True] * 4 + [False] * 2 + [True])).iloc[-1]


def test_all_reachable_transitions():
    seen = set()
    todo = {BASE}
    while todo:
        prev = todo.pop()
        seen.add(prev)
        for stress, tech in product([True, False], repeat=2):
            new = advance(prev, stress, tech)
            assert np.isclose(new.sum(), 1)
            assert abs(new - np.array(prev)).max() <= STEP + 1e-10
            assert np.all(new >= 0) and abs(new - np.array(BASE)).max() <= 0.05000001
            assert 0.20 <= new[2] <= 0.25
            assert new[2] == advance(prev, stress, not tech)[2]
            if tuple(new) not in seen:
                todo.add(tuple(new))
    assert len(seen) > 6


def test_causal_signals_and_fixed_equity_ablation():
    panel = load_market().prices
    cutoff = pd.Timestamp("2020-03-16")
    signal = features(panel)
    combined = decisions(signal)
    assert (combined.observed < combined.index).all()
    assert not combined.loc[~combined.ready.astype(bool), "stress_on"].any()
    assert combined.BND.equals(decisions(signal, model=STRESS).BND)
    assert (combined.VTI != decisions(signal, model=STRESS).VTI).any()
    changed = panel.copy()
    changed.loc[cutoff:, "SPY"] *= 1.5
    pd.testing.assert_frame_equal(
        combined.loc[:cutoff], decisions(features(changed)).loc[:cutoff]
    )
    pd.testing.assert_frame_equal(
        combined.loc[:cutoff], decisions(features(panel.loc[:cutoff]))
    )
    with pytest.raises(ValueError):
        Policy(lag=0)


def test_signal_above_threshold_without_persistence_stays_at_anchor():
    x = features(load_market().prices)
    x["stress_on"] = False
    x["tech_on"] = False
    x["vol_rank"] = 1.0
    x["stress_days"] = 4
    np.testing.assert_allclose(
        decisions(x)[list(ASSETS)].values, np.tile(BASE, (len(decisions(x)), 1))
    )


def test_calendar_rolls_weekends_and_holidays_forward():
    idx = pd.to_datetime(
        ["2022-01-03", "2022-01-04", "2022-01-14", "2022-01-18", "2022-02-01"]
    )
    assert list(schedule(idx)) == list(idx[[0, 3, 4]])


@pytest.fixture()
def quotes():
    return {
        k: pd.read_parquet(ROOT / "data/raw/tiingo" / f"{k}.parquet") for k in UNIVERSE
    }


@pytest.mark.parametrize("kind", ["split", "factor", "hole", "volume"])
def test_quarantine(quotes, kind):
    x = quotes["BND"].copy()
    i = x.index[-12]
    if kind == "split":
        x.loc[i:, "adjClose"] *= 0.3
    elif kind == "factor":
        x.loc[i:, "adjClose"] *= 0.98
    elif kind == "hole":
        x = x.drop(i)
    else:
        x.loc[i, "volume"] = 0
    m = validate(dict(quotes, BND=x))
    assert m.alerts and m.prices.index[-1] == quotes["BND"].loc[i - 1, "date"]


def test_duplicate_or_missing_prices_fail_closed(quotes):
    x = quotes["VTI"]
    with pytest.raises(ValueError):
        validate(dict(quotes, VTI=pd.concat([x, x.tail(1)])))
    with pytest.raises(ValueError):
        validate(dict(quotes, VTI=x.assign(adjClose=np.nan)))


def test_journal_never_backfills_or_revises(tmp_path):
    from dataclasses import replace

    from lab.audit import record

    m = load_market()
    path = tmp_path / "audit.csv"
    now = m.through.tz_localize("UTC") + pd.Timedelta(days=1)
    assert record(m, "initial", now, path)
    original = path.read_bytes()
    assert not record(m, "changed", now, path)
    assert not record(replace(m, prices=m.prices.iloc[:-1]), "older", now, path)
    assert path.read_bytes() == original and len(pd.read_csv(path)) == 1
    with pytest.raises(ValueError):
        record(m, "future", now - pd.Timedelta(days=3), tmp_path / "future.csv")
