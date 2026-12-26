"""Close-to-close portfolio accounting with external cash flows and two-sided costs."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .market import ASSETS, START
from .policy import (
    BASE,
    COMBINED,
    DEFAULT_POLICY,
    FIXED,
    MODELS,
    WORLD,
    decisions,
    features,
)


@dataclass(frozen=True)
class Plan:
    initial: float = 1000.0
    contribution: float = 250.0
    bps: float = 5.0
    sales: bool = True

    def __post_init__(self):
        if (
            not np.isfinite([self.initial, self.contribution, self.bps]).all()
            or self.initial <= 0
            or self.contribution < 0
            or not 0 <= self.bps <= 100
        ):
            raise ValueError("Invalid plan")


def execute(holdings, weights, cash, rate, sales):
    """Self-financing fill. Return dollar holdings, transaction cost and dollars sold."""
    value = holdings.sum()
    if not sales:
        available = cash / (1 + rate)
        if not available:
            return holdings.copy(), 0.0, 0.0
        need = np.maximum(weights * (value + available) - holdings, 0)
        return holdings + available * need / need.sum(), cash - available, 0.0
    fee = 0.0
    for _ in range(12):
        after = weights * (value + cash - fee)
        revised = rate * np.abs(after - holdings).sum()
        if abs(revised - fee) <= 1e-12 * (1 + value + cash):
            break
        fee = revised
    after = weights * (value + cash - revised)
    return after, revised, np.maximum(holdings - after, 0.0).sum()


def simulate(panel, ledger, plan, world=False, *, fixed_split=False):
    """Mark to market, issue units for cash at the close, then charge trading costs."""
    assets = ["VT"] if world else list(ASSETS)
    prices = panel[assets].to_numpy(dtype=float)
    if (
        len(prices) < 2
        or not (np.isfinite(prices) & (prices > 0)).all()
        or panel.index.has_duplicates
        or not panel.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid price history")
    dates = ledger.index.intersection(panel.index)
    if not ledger.index.is_unique or not ledger.index.is_monotonic_increasing:
        raise ValueError("Invalid order dates")
    if not (ledger.loc[dates, "observed"] < dates).all():
        raise ValueError("Signal must precede execution")
    w = ledger.loc[dates, list(ASSETS)].to_numpy(float)
    if (
        not np.isfinite(w).all()
        or (w < 0).any()
        or not np.allclose(w.sum(axis=1), 1.0, rtol=0, atol=1e-10)
    ):
        raise ValueError("Invalid target weights")
    orders = dict(zip(panel.index.get_indexer(dates), w))
    result = np.zeros((len(prices), 7 + len(assets)))
    holdings = np.zeros(len(assets))
    wealth, index = 0.0, 1.0
    for i, price in enumerate(prices):
        if i:
            holdings *= price / prices[i - 1]
        before = holdings.sum()
        flow = plan.initial if i == 0 else 0.0
        fee = sold = 0.0
        if i in orders or i == 0:
            if i in orders:
                flow += plan.contribution
            target = np.ones(1) if world else orders.get(i, np.array(BASE))
            if fixed_split:
                # Allocate only the incoming dollars, irrespective of past drift.
                net = flow / (1 + plan.bps / 10000)
                holdings += net * np.array(BASE)
                fee = flow - net
            else:
                holdings, fee, sold = execute(
                    holdings, target, flow, plan.bps / 10000, plan.sales
                )
        growth = before / wealth if i else 1.0
        wealth = holdings.sum()
        growth *= wealth / (before + flow)
        index *= growth
        result[i, :7] = (
            wealth,
            flow,
            fee,
            sold,
            sold / before if before else 0.0,
            growth - 1,
            index,
        )
        result[i, 7:] = holdings / wealth
    df = pd.DataFrame(
        result,
        index=panel.index,
        columns=[
            "wealth",
            "flow",
            "cost",
            "sold",
            "turnover",
            "return",
            "index",
            *assets,
        ],
    )
    df["drawdown"] = df["index"] / df["index"].cummax().clip(lower=1) - 1
    return df


def compare(prices, plan=Plan(), policy=DEFAULT_POLICY, start=START, end=None):
    """Build policy memory from inception even when the investment starts later."""
    full = prices.loc[:end] if end is not None else prices
    x = features(full, policy)
    panel = full.loc[max(START, pd.Timestamp(start)) :]
    if len(panel) < 2:
        raise ValueError("Choose at least two trading days")
    ledgers = {k: decisions(x, policy, k) for k in MODELS if k != WORLD}
    runs = {
        k: simulate(panel, ledgers.get(k, ledgers[FIXED]), plan, k == WORLD)
        for k in MODELS
    }
    return runs, ledgers


def summarize(run):
    years = (run.index[-1] - run.index[0]).days / 365.2425
    trough = run.drawdown.idxmin()
    peak = run.loc[:trough, "index"].idxmax()
    recovery = run.loc[trough:, "index"].ge(max(1, run.loc[peak, "index"]))
    return {
        "Ending wealth": run.wealth.iloc[-1],
        "TWR": run["index"].iloc[-1] - 1,
        "CAGR": run["index"].iloc[-1] ** (1 / years) - 1 if years >= 1 else np.nan,
        "Volatility": run["return"].iloc[1:].std() * np.sqrt(252)
        if years >= 1
        else np.nan,
        "Max drawdown": run.drawdown.min(),
        "Trough": str(trough.date()),
        "Recovered": str(recovery.idxmax().date()) if recovery.any() else "Open",
        "Sales / year": run.turnover.sum() / years if years >= 1 else np.nan,
        "Costs": run.cost.sum(),
    }


def paired_interval(active, reference, block=63, draws=2000):
    """Circular paired block bootstrap for the annualized arithmetic active mean."""
    if not active.index.equals(reference.index):
        raise ValueError("Unpaired paths")
    diff = (active["return"] - reference["return"]).iloc[1:].to_numpy()
    n = len(diff)
    if block < 1 or draws < 1:
        raise ValueError("Invalid bootstrap parameters")
    if n < max(504, 8 * block):
        return None
    rng = np.random.default_rng(42)
    cs = np.cumsum(np.r_[0.0, diff, diff[:block]])
    starts = rng.integers(0, n, (draws, (n + block - 1) // block))
    lengths = np.full(starts.shape[1], block)
    lengths[-1] = n - block * (starts.shape[1] - 1)
    means = (cs[starts + lengths] - cs[starts]).sum(axis=1) * 252 / n
    lo, hi = np.quantile(means, [0.025, 0.975])
    return diff.mean() * 252, lo, hi


def average_mix_check(panel, ledger, plan):
    """Ex-post attribution only. Never feed sample means to the live policy."""
    dates = ledger.index.intersection(panel.index)
    if len(dates) < 2:
        return None
    constant = ledger.loc[dates].copy()
    mean = constant[list(ASSETS)].mean()
    constant.loc[:, list(ASSETS)] = mean.to_numpy()
    return mean, simulate(panel, constant, plan)


SPLIT = "Fixed split"
NO_SALES = "Signals · no sales"
REBALANCE = "Signals · rebalance"


def scenario_paths(prices, runs, ledgers, plan):
    """Add the two legacy execution comparisons without changing the paired tests."""
    panel = prices.loc[runs[FIXED].index]
    other = replace(plan, sales=not plan.sales)
    return {
        **runs,
        SPLIT: simulate(panel, ledgers[FIXED], plan, fixed_split=True),
        NO_SALES if plan.sales else REBALANCE: simulate(
            panel, ledgers[COMBINED], other
        ),
    }


def coincident(series):
    """Group only series identical along the entire plotted path up to float noise."""
    groups = []
    for name, y in series.items():
        for group in groups:
            if np.allclose(y, series[group[0]], rtol=1.0e-12, atol=1.0e-12):
                group.append(name)
                break
        else:
            groups.append([name])
    return [group for group in groups if len(group) > 1]
