"""Append one observation per close. No retroactive generation or revision."""

import csv
from pathlib import Path

import pandas as pd

from .market import ROOT
from .policy import ASSETS, advance, decisions, features

JOURNAL = ROOT / "data/audit/observations.csv"


def record(market, revision, recorded, path: Path = JOURNAL):
    if market.alerts:
        raise ValueError("Cannot journal quarantined prices")
    now = pd.Timestamp(recorded).tz_convert("UTC")
    dt = market.prices.index[-1]
    if now.tz_localize(None).normalize() < dt:
        raise ValueError("Future close")
    if path.exists():
        with path.open(newline="") as src:
            rows = list(csv.DictReader(src))
        if rows and rows[-1]["close_date"] >= str(dt.date()):
            return False
    x = features(market.prices)
    row = x.iloc[-1]
    last = decisions(x).iloc[-1]
    conditional = advance(last[list(ASSETS)], row.stress_on, row.tech_on)
    item = {
        "close_date": str(dt.date()),
        "captured_utc": now.isoformat(),
        "revision": revision,
        "last_review": str(last.name.date()),
    }
    for key in [
        "ready",
        "vol_rank",
        "drawdown",
        "tech_rank",
        "stress_days",
        "tech_days",
        "stress_on",
        "tech_on",
    ]:
        item[key] = row[key]
    item.update(
        {f"if_review_{name}": value for name, value in zip(ASSETS, conditional)}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.exists()
    with path.open("a", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=item.keys(), lineterminator="\n")
        if header:
            writer.writeheader()
        writer.writerow(item)
    return True
