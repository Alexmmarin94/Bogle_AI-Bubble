"""Small experiments. The examples never edit the user's portfolio or backtest."""

import numpy as np
import pandas as pd

from .policy import BASE, advance, confirmed


def target_path(stress, tech, reviews):
    """Start at the fixed weights. Hold the selected signals for N reviews, then release."""
    weights = np.array(BASE)
    rows = [weights]
    for i in range(reviews + 3):
        weights = advance(weights, stress and i < reviews, tech and i < reviews)
        rows.append(weights)
    return np.array(rows)


def confirmation_example(pattern):
    hits = pd.Series([c == "Y" for c in pattern], dtype=bool)
    return int(hits.sum()), bool(confirmed(hits).iloc[-1])


def cash_example(first, second, deposit):
    """Two periods and a deposit at the midpoint. No fees or taxes in this example."""
    midway = 1000 * (1 + first)
    end = (midway + deposit) * (1 + second)
    return [
        midway,
        midway + deposit,
        end,
        end - 1000 - deposit,
        (1 + first) * (1 + second) - 1,
    ]


def fee_path(years, annual_fee, initial=10000.0, gross_return=0.06):
    """Deduct each year's percentage fee after growth. Year zero is the initial balance."""
    factor = (1 + gross_return) * (1 - annual_fee)
    return pd.Series(initial * factor ** np.arange(years + 1), name="balance")
