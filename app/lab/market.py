"""Read-only input validation shared by Streamlit and the scheduled refresh."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ("VTI", "VXUS", "BND")
UNIVERSE = (*ASSETS, "VT", "SPY", "QQQ", "SOXX", "RSP")
CONTEXT = {
    "VIXCLS": "VIX",
    "BAMLH0A0HYM2": "High yield spread",
    "T10Y3M": "10Y minus 3M",
    "DGS10": "10Y yield",
    "NFCI": "Financial conditions",
}
START = pd.Timestamp("2012-01-01")


@dataclass(frozen=True)
class Market:
    prices: pd.DataFrame
    alerts: tuple[str, ...]
    excluded: int
    through: pd.Timestamp


def check_quotes(frame, ticker):
    x = frame[["date", "adjClose", "close", "volume"]].copy()
    x["date"] = pd.to_datetime(x.date, utc=True).dt.tz_localize(None).dt.normalize()
    if x.date.isna().any() or x.date.duplicated().any():
        raise ValueError(f"{ticker} has missing or duplicate dates")
    x = x.set_index("date").sort_index().apply(pd.to_numeric)
    if (
        not np.isfinite(x.values).all()
        or (x[["close", "adjClose"]] <= 0).any().any()
        or (x.volume < 0).any()
    ):
        raise ValueError(f"{ticker} has invalid quotes")
    x = x.loc[x.volume > 0]
    if x.empty:
        raise ValueError(f"{ticker} has no traded observations")
    return x


def validate(frames):
    """Quarantine the suffix after the first suspect close. Never impute a price."""
    quotes = {k: check_quotes(frames[k], k) for k in UNIVERSE}
    panel = pd.concat({k: x.adjClose for k, x in quotes.items()}, axis=1).sort_index()
    panel = panel.loc[max(x.index.min() for x in quotes.values()) :]
    if panel.empty:
        raise ValueError("No common history")
    alerts, bad = [], []
    for k, x in quotes.items():
        factor = x.adjClose / x.close
        anomalies = {
            "adjustment factor reversal": factor.pct_change(fill_method=None) < -0.0005,
            "adjusted move above 35%": x.adjClose.pct_change(fill_method=None).abs()
            > 0.35,
        }
        for label, mask in anomalies.items():
            hits = mask.loc[panel.index.min() :]
            if hits.any():
                dt = hits[hits].index[0]
                alerts.append(f"{k} · {dt.date()} · {label}")
                bad.append(dt)
    holes = panel.isna().any(axis=1)
    if holes.any():
        dt = holes[holes].index[0]
        missing = ", ".join(panel.columns[panel.loc[dt].isna()])
        alerts.append(f"{dt.date()} · missing common quotes for {missing}")
        bad.append(dt)
    gap = panel.index.to_series().diff().dt.days.gt(7)
    if gap.any():
        dt = gap[gap].index[0]
        alerts.append(f"{dt.date()} · gap longer than seven days")
        bad.append(dt)
    through = panel.index[-1]
    if bad:
        panel = panel.loc[panel.index < min(bad)]
    if (
        panel.empty
        or panel.index.min() > START
        or panel.index.max() < START + pd.Timedelta(days=365)
    ):
        raise ValueError("Insufficient common price history for the research window")
    excluded = sum(int((x.volume == 0).sum()) for x in frames.values())
    return Market(panel, tuple(alerts), excluded, through)


def load_market(root=ROOT):
    return validate(
        {
            k: pd.read_parquet(root / "data/raw/tiingo" / f"{k}.parquet")
            for k in UNIVERSE
        }
    )


def fingerprint(root=ROOT):
    paths = [root / "data/raw/tiingo" / f"{k}.parquet" for k in UNIVERSE]
    return tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in paths)


def macro_snapshot(asof, root=ROOT):
    """Revised series have no reliable historical publication clock. Display only."""
    rows = []
    for k, label in CONTEXT.items():
        path = root / "data/raw/fred" / f"{k}.parquet"
        row = {
            "Series": label,
            "ID": k,
            "Observed": "Unavailable",
            "Value": None,
            "Age": None,
        }
        if path.is_file():
            df = (
                pd.read_parquet(path, columns=["date", "value"])
                .dropna()
                .sort_values("date")
            )
            df = df.loc[df.date <= asof]
            if not df.empty:
                last = df.iloc[-1]
                row.update(
                    Observed=str(last.date.date()),
                    Value=float(last.value),
                    Age=int((asof - last.date).days),
                )
        rows.append(row)
    return pd.DataFrame(rows)
