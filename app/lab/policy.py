"""One causal rule for both the display and the historical ledger."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .market import ASSETS, START

FIXED = "Fixed mix"
STRESS = "Stress only"
COMBINED = "Stress + tech"
WORLD = "VT equity"
MODELS = (FIXED, STRESS, COMBINED, WORLD)
BASE = (0.56, 0.24, 0.20)
STEP = 0.02
DEFENSIVE = 0.05
ROTATE = 0.015


@dataclass(frozen=True)
class Policy:
    percentile: float = 0.90
    lag: int = 1

    def __post_init__(self):
        if (
            not 0.5 <= self.percentile < 1
            or not isinstance(self.lag, int)
            or self.lag < 1
        ):
            raise ValueError("Invalid percentile or execution lag")


DEFAULT_POLICY = Policy()


def confirmed(raw):
    # Require the latest close as well as a majority. An isolated reversal is never a new signal.
    return raw & raw.rolling(7, min_periods=7).sum().ge(5)


def rank(s):
    return s.rolling(756, min_periods=252).rank(pct=True, method="average")


def features(panel, policy=DEFAULT_POLICY):
    """Rank the latest observation against its own trailing window, including today."""
    if not panel.index.is_monotonic_increasing or not panel.index.is_unique:
        raise ValueError("Prices must be sorted and unique")
    x = pd.DataFrame(index=panel.index)
    spy = panel.SPY
    x["drawdown"] = spy / spy.rolling(252).max() - 1
    x["volatility"] = spy.pct_change(fill_method=None).rolling(21).std() * np.sqrt(252)
    x["vol_rank"] = rank(x.volatility)
    for name, a, b in [
        ("growth", "QQQ", "SPY"),
        ("chips", "SOXX", "SPY"),
        ("breadth", "SPY", "RSP"),
    ]:
        x[name] = (panel[a] / panel[b]).pct_change(126, fill_method=None)
        x[name + "_rank"] = rank(x[name])
    ranks = x[["growth_rank", "chips_rank", "breadth_rank"]]
    x["tech_rank"] = ranks.median(axis=1, skipna=False)
    x["ready"] = x[["drawdown", "vol_rank", "tech_rank"]].notna().all(axis=1)
    x["stress"] = x.ready & (x.drawdown <= -0.08) & (x.vol_rank >= policy.percentile)
    x["tech"] = x.ready & (x.tech_rank >= policy.percentile)
    for k in ("stress", "tech"):
        x[k + "_days"] = x[k].rolling(7, min_periods=1).sum().astype(int)
        x[k + "_on"] = confirmed(x[k])
    return x


def schedule(index):
    """First common traded close on or after the 1st and 15th in each month."""
    month = index.to_period("M")
    half = pd.MultiIndex.from_arrays([month, index.day >= 15])
    return index[~half.duplicated()]


def advance(previous, defensive, rotation):
    """Move toward the desired stock share, then apply an independent regional budget."""
    prev = np.array(previous, dtype=float)
    # The equity path is identical with and without the regional overlay.
    stock_move = np.clip(
        (DEFENSIVE if defensive else 0.0) - (prev[2] - BASE[2]), -STEP, STEP
    )
    bonds = prev[2] + stock_move
    # Limit the regional transfer to the remaining per-fund budget.
    us = (1 - bonds) * 0.70 - (ROTATE if rotation else 0.0)
    us = np.clip(
        us,
        max(prev[0] - STEP, 1 - bonds - prev[1] - STEP),
        min(prev[0] + STEP, 1 - bonds - prev[1] + STEP),
    )
    return np.round([us, 1 - bonds - us, bonds], 12)


def decisions(x, policy=DEFAULT_POLICY, model=COMBINED):
    if model not in (FIXED, STRESS, COMBINED):
        raise ValueError("Unknown rule")
    dates = schedule(x.index)
    dates = dates[dates >= START]
    history = x.shift(policy.lag).loc[dates]
    known = x.index.to_series().shift(policy.lag).loc[dates]
    targets = []
    prev = np.array(BASE)
    for row in history.itertuples():
        if pd.isna(row.ready) or not row.ready:
            targets.append(np.array(BASE))
            continue
        prev = advance(
            prev, model != FIXED and row.stress_on, model == COMBINED and row.tech_on
        )
        targets.append(prev)
    ledger = pd.DataFrame(targets, index=dates, columns=ASSETS)
    ledger.index.name = "execution"
    ledger["observed"] = known
    for key in [
        "ready",
        "stress_on",
        "tech_on",
        "stress_days",
        "tech_days",
        "vol_rank",
        "drawdown",
        "tech_rank",
    ]:
        ledger[key] = history[key]
    return ledger
