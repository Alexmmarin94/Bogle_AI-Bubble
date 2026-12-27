# Bogle & AI Bubble

[Open the Streamlit app](https://bogleai-bubble-3gnctcftcpciv3izgvssyt.streamlit.app/) · [Research protocol](content/learn/daily_state_tilts_and_indicators.md) · [Test runs](https://github.com/Alexmmarin94/Bogle_AI-Bubble/actions/workflows/test.yml)

**Can market signals improve a simple index portfolio?** John C. Bogle championed broad diversification, low costs and staying invested for the long term. Our three-fund reference applies those principles. The 80/20 allocation, review dates and tactical rules are choices for this study. The matched comparisons hold the funding schedule and execution policy constant and change one decision rule at a time. It also lets you plan a contribution with your own example balances.

## How to read the experiment

| Portfolio | Target | What it tests |
|---|---|---|
| Fixed mix | 56% VTI, 24% VXUS, 20% BND | Matched reference |
| Stress only | Up to 5 percentage points more bonds | Whether reacting to a drawdown and unusually high volatility helps |
| Stress + tech | Same equity target, up to 1.5 points shifted toward VXUS relative to the desired 70/30 stock split | Incremental value of a regional tilt under concentrated leadership |
| VT equity | Global equity | Context with a different risk budget |

These are hypothetical scenarios. Tech leadership is a proxy for concentration. Market prices alone cannot identify an AI bubble or assign a crash probability. The examples are in nominal USD and omit taxes, FX conversion and individual constraints.

The default simulation starts in January 2012. It invests USD 1,000 plus USD 250 at the first common close on or after the 1st and 15th, including the first session. It uses prior-close signals and assumes 5 bp per dollar traded on both purchases and sales. The web app lets you vary dates, deposits, costs, execution lag, signal cutoffs and whether selling is allowed.

- **Overview** compares ending balances, compound growth and drawdown. Choose a period or drag a rectangle to zoom in Portfolio history. Double-click to reset the zoom. Chart windows keep existing holdings, prior peaks and cumulative growth. The summary always covers the full history. Use Backtest for a fresh start.
- **Portfolio** calculates purchases, sales, estimated costs, remaining drift and the minimum contribution needed to rebalance without selling.
- **Signals** explains stress, leadership, rolling ranks and confirmation. Revised FRED figures are context only.
- **Backtest** opens with six time-weighted return paths to separate performance from deposits. Switch to Wealth to compare account balances or Gap vs fixed to inspect small differences. It includes a fixed split of new money with no sales, both signal execution modes, the matched comparisons and VT. Choose a quick period, edit either date or drag the date slider to rerun. Chart zoom only changes the view. Separate dollar gaps and overlap labels make close paths easier to interpret.
- **[Learn & glossary](https://bogleai-bubble-3gnctcftcpciv3izgvssyt.streamlit.app/Learn_Glossary)** explains Bogle’s philosophy with an interactive fee comparison and a rebalancing example. It also offers a first tour, a signal simulator, a deposit experiment, a searchable glossary and the full research protocol under **Method & data**. The Rules lab uses the same confirmation and weight limits as the backtest. The teaching examples run separately from investor inputs.

Open **Glossary** beside a page guide to look up a term without leaving the current experiment. Search accepts English names and tickers as well as common Spanish terms such as *caída máxima*, *rebalanceo* and *rentabilidad*.

### Interpretation

The strategy was designed after observing market history. All reconstructed results are retrospective. The simulation enforces causality within each price history but cannot recreate historical data vintages. The sensitivity grid uses the same sample and should not be used to select a winner. Compare the combined model to stress only to isolate the tech rule. A lower drawdown may simply reflect lower average stock exposure.

## Reproduce locally

Use Python 3.11 or 3.12 from the repository root. No keys are needed to run the app or tests with the committed data.

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q
python scripts/99_update_all.py --offline --export reports
python -m streamlit run app/Home.py
```

| Path | Responsibility |
|---|---|
| [market.py](app/lab/market.py) | Common traded calendar and input validation |
| [policy.py](app/lab/policy.py) | Trailing signals, confirmation, target budgets and decision dates |
| [backtest.py](app/lab/backtest.py) | Trading, unitized returns, drawdown and paired resampling |
| [refresh.py](scripts/refresh.py) | Complete Tiingo refresh and FRED context |
| [tests](tests) | Accounting invariants, causality, data quality, UI and refresh checks |

### Data refresh and credentials

The [daily job](.github/workflows/daily_refresh.yml) runs at 06:30 UTC and supports manual dispatch. The scheduled runner reads GitHub Actions secrets in a single step. Preferred names are `TIINGO_API_KEY` and `FRED_API_KEY`. Individual values take precedence over the existing `STREAMLIT_SECRETS_TOML` bundle. Streamlit reads only the resulting parquet files. Local refresh can use the same environment variables or an ignored local TOML file. Never commit credentials or include them in logs. Previously exposed credentials need replacement at their providers.

Complete histories are reloaded for eight ETFs to keep historical adjustments consistent across distributions and splits. Only validated files are published. Tiingo adjusted prices are treated as total-return proxies. No missing price is forward-filled. The most recent valid session and any data quarantine are visible in the interface.

### Forward monitoring

The refresh records just the latest observed close in `data/audit/observations.csv`, preserving the first capture time, code revision, signal states and conditional next-review weights. The log starts at deployment. It never retroactively fills missing dates. Use each timestamp to determine whether a reading was available at a real decision time. These observations are separate from all reconstructed performance.

### Changes from version 1

The current app computes its targets and paths from the same pure functions on demand. Old screenshots, generated `data/state` tables, research notes predating this protocol and numbered scripts 01–08 are historical materials. Their assumptions, backtest results and indicator labels are superseded. The deployed entry point and the four existing page routes remain available.
