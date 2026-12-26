### 1 · A matched comparison

The question is how much a small tactical change adds after trading costs. The fixed reference targets **56% VTI, 24% VXUS and 20% BND**. All three portfolios share the same funding, trading convention and instruments. VT provides a global equity reference with no dedicated bond allocation. Two additional paths separate execution choices. **Fixed split** always allocates new money 56/24/20 without correcting drift. The combined **Signals** strategy is also shown with the opposite selling policy. The paired tests still compare only strategies with the same execution policy.

| Portfolio | Rule | Comparison |
|---|---|---|
| Fixed mix | Restore the 56/24/20 weights | Reference |
| Stress only | Temporarily raise the bond target | Compare with fixed |
| Stress + tech | Also adjust the US versus ex-US split | Compare with stress only |

The tactical rules are deliberately small, uncalibrated hypotheses. A fixed portfolio is the default for the contribution calculator. The stress and tech rules can lag a rebound or incur extra trading costs. A smaller drawdown can also reflect lower average stock exposure.

### 2 · Two distinct signals

- **Stress** requires an SPY close at least 8% below its highest adjusted close in 252 sessions and annualized 21-session sample volatility at or above its 90th percentile. Volatility uses the square root of 252.
- **Tech leadership** takes the median of the percentile ranks of three 126-session relative returns. The ratios are QQQ/SPY, SOXX/SPY and SPY/RSP. A high ratio return means the numerator outperformed the denominator. The third ratio measures concentration indirectly. The proxies overlap and cannot identify AI overvaluation. The default condition is a median at or above P90.
- **Ranks** use at most 756 observations through the observation date, with at least 252 valid values and average ranks for ties. The policy stays at the baseline during initial warm-up. Both conditions must have data available before either is evaluated.
- **Confirmation** requires the condition on the signal date and on at least five of the last seven sessions including that date. Once it fails, its desired tilt is zero. Existing targets may take several reviews to unwind.

### 3 · Target weights

At each review the bond target moves toward 25% under confirmed stress and 20% otherwise. US stock normally gets 70% of remaining equity. Confirmed tech leadership shifts 1.5 percentage points of total wealth from VTI to VXUS in the combined strategy. It cannot change the total equity target.

The maximum change per fund per review is **2 percentage points**. First set the bond target, then clip the desired US weight to satisfy both stock funds' step limits. VXUS gets the balance. Equity targets remain between 75% and 80%. These limits apply to **targets**. Price drift and limited deposits can put actual holdings outside them.

### 4 · Timing and trading costs

Quick periods count back from the latest common traded close. Both boundaries are inclusive. Non-trading starts roll forward and ends roll back. A window with fewer than two closes expands to use the previous available close as well, with a notice. Date controls restart the investment. Dragging a box on the chart changes only the view. Coincident curves have matching values throughout the plotted period within numerical tolerance.

Reviews occur at the first common traded close on or after the 1st and 15th. Signals use the previous common close by default. A longer lag can be selected. Dates before the investment start contribute to signal history and target memory. The initial deposit goes to the fixed mix unless the start is a review date. A scheduled deposit on that date also enters the account.

**Full rebalance** solves for post-cost wealth with a proportional charge on every dollar bought or sold, including initial purchases. The default 5 basis points per side is an assumption. **Contributions only** deducts buying costs and divides available cash in proportion to positive dollar gaps against post-deposit target values. There are no sales. Fractional shares and close-price fills are idealizations. Taxes, FX conversion, inflation, fixed commissions, market impact and individual constraints are omitted.

### 5 · Performance and uncertainty

Each close marks existing holdings to market. Let *B* be wealth immediately before a deposit, *C* the deposit and *V* closing wealth after costs. Daily growth equals the market growth factor multiplied by *V / (B + C)*. On the first date the market factor is one. Linking these factors removes deposits while retaining costs.

- **TWR** is growth of one initial dollar minus one. **CAGR** compounds this growth over actual calendar days divided by 365.2425. **Volatility** annualizes daily sample standard deviation. Annualized metrics require at least a year.
- **Drawdown** compares the unit value to its running high, including the initial dollar. Recovery means regaining that high. Wealth includes deposits and is never the drawdown denominator.
- **Sales / year** sums sales divided by pre-trade wealth at each close and scales by elapsed years. The cost line includes buys too.
- **Uncertainty** uses paired circular blocks of daily return differences. The interval describes a historical arithmetic mean scaled by 252. It excludes the opening trade and assumes blocks reasonably represent recurring conditions. Rare shocks, changing regimes, choice of rules and repeated exploration limit its interpretation.

### 6 · Data boundaries

Tiingo adjusted closes are refreshed as complete histories to incorporate distributions and splits. Each fund must have positive prices, unique dates and positive traded volume. An unmatched date, a gap longer than seven days, a daily adjusted move above 35% in absolute value or an adjustment-factor decline greater than 5 basis points triggers review. These are conservative data checks. They can flag genuine market events. A failed refresh leaves the previous published snapshot in place. The app cuts suspect input files at the first flagged session and warns when prices are older than seven calendar days.

FRED readings are context only. Historical revisions and release delays make a current download unsuitable for reconstructing past information sets. The historical simulation is retrospective, conditional on the selected ETFs and revised price history. It provides no live track record. Version 1 results and screenshots used different rules and adjustments and are superseded.

[Rebalancing and cash flows · Vanguard](https://investor.vanguard.com/investor-resources-education/portfolio-management/rebalancing-your-portfolio)  ·  [Historical vintages · St. Louis Fed](https://fred.stlouisfed.org/docs/api/fred/alfred.html)  ·  [Performance measurement · CFA Institute](https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/overview-of-the-global-investment-performance-standards)
