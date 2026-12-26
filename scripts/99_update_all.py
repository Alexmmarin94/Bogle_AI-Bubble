"""Rebuild current data or reproduce the default research report offline."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from lab.backtest import compare, summarize  # noqa: E402
from lab.market import load_market  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use existing market data without any credentials",
    )
    parser.add_argument("--export", type=Path, help="Directory for CSV tables")
    args = parser.parse_args()
    if not args.offline:
        from refresh import refresh

        refresh()
    market = load_market()
    if market.alerts:
        raise ValueError(" | ".join(market.alerts))
    runs, ledgers = compare(market.prices)
    report = pd.DataFrame({name: summarize(run) for name, run in runs.items()}).T
    print(f"Through {market.through.date()}")
    print(report.to_string())
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        report.to_csv(args.export / "summary.csv")
        pd.concat(runs, names=["strategy", "date"]).to_csv(args.export / "paths.csv")
        pd.concat(ledgers, names=["strategy", "execution"]).to_csv(
            args.export / "decisions.csv"
        )


if __name__ == "__main__":
    main()
