"""Calendar windows resolved against the shared, validated trading index."""

from datetime import date

import pandas as pd

from .market import START

PERIODS = (
    "All",
    "1W",
    "1M",
    "3M",
    "6M",
    "YTD",
    "1Y",
    "2Y",
    "3Y",
    "5Y",
    "10Y",
    "Custom",
)


def trading_window(index, start, end) -> tuple[date, date]:
    """Inclusive bounds. A single close needs its predecessor for a return."""
    days = index[index >= START]
    if len(days) < 2:
        raise ValueError("At least two common closes are required.")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start > end:
        raise ValueError("Start date must be on or before the end date.")
    right = int(days.searchsorted(end, side="right")) - 1
    if right < 1:
        raise ValueError(f"Choose an end date on or after {days[1]:%d %b %Y}.")
    left = min(int(days.searchsorted(start)), right - 1)
    return days[left].date(), days[right].date()


def preset_window(index, name) -> tuple[date, date]:
    if name not in PERIODS or name == "Custom":
        raise ValueError("Expected a predefined window")
    last = index[-1]
    if name == "All":
        first = START
    elif name == "YTD":
        first = last.replace(month=1, day=1)
    else:
        unit = {"W": "weeks", "M": "months", "Y": "years"}[name[-1]]
        first = last - pd.DateOffset(**{unit: int(name[:-1])})
    return trading_window(index, first, last)
