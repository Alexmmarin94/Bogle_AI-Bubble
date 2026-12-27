"""Definitions shared by the learning page and the in-place reference."""

import re
import unicodedata

# Keep the interface in English. Short search aliases also support Spanish queries.
TERMS = {
    "Portfolio basics": [
        (
            "John C. Bogle / Bogleheads",
            "Vanguard founder John Bogle advocated broad, low-cost index investing and long-term discipline. The Bogleheads community applies those ideas in many ways. The 80/20 mix and signal rules are choices we made for this experiment.",
            "jack filosofía bogle inversión pasiva indexada",
        ),
        (
            "Index fund",
            "A fund that aims to follow a benchmark such as a broad stock index. It can hold all constituents or a representative sample. An index fund still bears the risks of the market it tracks.",
            "fondo indexado indice passive investing",
        ),
        (
            "Expense ratio",
            "Annual fund operating expenses as a share of assets. At 0.10%, an average balance of USD 10,000 costs about USD 10 per year. The backtest uses fund prices that already reflect these expenses. It models trading fees separately.",
            "TER costes gastos corrientes comisión anual",
        ),
        (
            "Market timing",
            "Changing exposure in response to a view about the market. Restoring a fixed stock weight after a decline is rebalancing. Changing that target in response to market stress is a tactical decision.",
            "gestión táctica timing",
        ),
        (
            "Stock / equity",
            "A share of ownership in a company. The equity weight adds US and international stocks. In the fixed mix it is 56% + 24% = 80%.",
            "acciones renta variable",
        ),
        (
            "Bond",
            "A loan to a government or company. Bond prices can fall when yields rise or credit deteriorates. A bond fund can lose money even when its borrowers keep paying.",
            "bonos renta fija",
        ),
        (
            "ETF",
            "An exchange-traded fund holds a basket of investments and trades on an exchange. VTI is one ticker but represents many companies.",
            "ticker fondo cotizado",
        ),
        (
            "VTI · VXUS · BND",
            "The three funds held by the model cover US stocks, stocks outside the US and US investment-grade bonds, respectively. Their fixed targets are 56%, 24% and 20%.",
            "fondos cartera",
        ),
        (
            "Asset allocation / target",
            "The intended share of wealth in each investment. Putting 70% of an 80% stock allocation in the US gives a 56% US weight in the whole portfolio.",
            "pesos objetivo 80/20",
        ),
        (
            "Diversification",
            "Spreading exposure across companies, markets or assets can reduce dependence on any one of them. Several funds holding the same large companies can still move together.",
            "diversificación",
        ),
        (
            "Benchmark",
            "A reference for comparison. Fixed mix uses the same three funds and trading policy as the two tactical rules. VT answers a different question about a fully invested stock portfolio.",
            "referencia comparador",
        ),
        (
            "VT equity",
            "The global stock ETF serves as a 100% equity comparison. A higher return can reflect its larger stock allocation. Compare its worst loss as well.",
            "world bolsa mundial",
        ),
        (
            "Fixed mix",
            "The reference always targets 56% VTI, 24% VXUS and 20% BND. With sales disabled it uses deposits to reduce gaps and may miss those weights.",
            "cartera fija",
        ),
        (
            "Fixed split",
            "Every deposit buys the funds in the original proportions. For USD 100 after costs that is 56, 24 and 20, even if US stocks are already overweight.",
            "reparto fijo",
        ),
    ],
    "Trading and deposits": [
        (
            "Contribution / deposit",
            "Cash added from outside the portfolio. The default backtest adds USD 250 on each scheduled review, including the first day if it is a review.",
            "aportación deposito flow cash DCA",
        ),
        (
            "Drift / gap",
            "Actual weight minus target. A 61% holding against a 56% target has a +5 percentage point gap. Remaining drift is the largest absolute gap after trading.",
            "desviación diferencia",
        ),
        (
            "Rebalancing",
            "Trading to bring weights closer to their targets. Full rebalance allows sales and accounts for costs on both buys and sells. It can generate turnover even if the targets stay fixed.",
            "rebalanceo full rebalance",
        ),
        (
            "Contributions only",
            "Use new cash to buy underweight funds in proportion to their dollar shortfalls. If the gaps are 30 and 10, the first fund gets 75% of the available purchase budget.",
            "sin ventas no sales",
        ),
        (
            "Minimum deposit",
            "The smallest deposit that can reach all targets without selling, at unchanged prices. A USD 600 holding with a 50% target needs a total portfolio of at least USD 1,200 after costs.",
            "minimum cash mínimo",
        ),
        (
            "Basis points (bp)",
            "One basis point is 0.01 percentage points. At 5 bp a USD 1,000 purchase costs USD 0.50. Selling USD 1,000 as well doubles that cost.",
            "bps puntos básicos fees trading cost",
        ),
        (
            "Percentage points (pp)",
            "Subtract two percentages to get their difference in points. From 20% to 22% is +2 pp, or a 10% increase relative to the starting weight.",
            "puntos porcentuales",
        ),
        (
            "Sales / year",
            "The sum of each sale divided by portfolio value just before trading, scaled to one year. Purchases also cost money, even if sales are zero.",
            "turnover rotación ventas",
        ),
        (
            "Review date / lag",
            "Targets are reviewed at the first common close on or after the 1st and 15th. A one-session lag uses the preceding close for signals. A weekend adds calendar days.",
            "execution retraso desfase revisión",
        ),
    ],
    "Signals and rules": [
        (
            "Stress only",
            "With confirmed stress this rule gradually increases the bond target toward 25%. Otherwise it moves back toward 20%. It may miss part of a rebound.",
            "estrés defensiva",
        ),
        (
            "Stress + tech",
            "Adds a regional shift to the stress rule. Confirmed tech leadership lowers the desired US allocation by 1.5 pp of total wealth and gives it to non-US stocks. Total equity stays the same as in Stress only.",
            "combined tecnología",
        ),
        (
            "SPY · QQQ · SOXX · RSP",
            "The four signal funds track the S&P 500, Nasdaq-100, semiconductor stocks and an equal-weight S&P 500, respectively. The three-fund portfolio holds none of these tickers directly.",
            "indicadores nasdaq semiconductores",
        ),
        (
            "Percentile / P90",
            "A rank near P90 means a reading is near the top tenth of its own recent history. It says nothing about a 90% chance of a crash. Ranks use 252 to 756 valid observations including the current one.",
            "percentil cutoff umbral",
        ),
        (
            "Realized volatility",
            "Measures how widely daily returns varied. Stress uses the sample standard deviation of 21 SPY returns multiplied by the square root of 252. Large moves in either direction increase it.",
            "volatilidad realizada",
        ),
        (
            "Rolling high / decline",
            "The stress rule measures SPY against its highest adjusted close over 252 sessions. A drop from 100 to 92 is −8%. This reference can fall when an old peak leaves the window.",
            "máximo caída",
        ),
        (
            "Relative performance",
            "Change in the price ratio over 126 sessions. If QQQ rises 10% and SPY rises 5%, QQQ/SPY rises by 1.10 ÷ 1.05 − 1, or 4.76%.",
            "ratio rendimiento relativo",
        ),
        (
            "Tech leadership / breadth",
            "QQQ/SPY and SOXX/SPY track relative strength. SPY/RSP compares larger-company influence with equal weights. The middle of their three ranks reaches P90 when at least two do. These overlapping proxies cannot measure AI valuation.",
            "mediana concentración amplitud bubble",
        ),
        (
            "Confirmation",
            "At least five of the last seven closes must qualify, including the latest. Five earlier hits followed by a miss leave the rule inactive. Stress and tech are checked separately.",
            "confirmación inactive confirmed 5/7",
        ),
        (
            "Step limit",
            "Each fund target can change by at most 2 pp per review. A move from 20% to 25% bonds takes at least three reviews. Market moves can push actual weights further.",
            "límite tilt",
        ),
        (
            "Warm-up",
            "The model stays at its baseline until it has enough prior prices to calculate both sets of indicators. A short investment window can still use earlier price history.",
            "historial",
        ),
    ],
    "Performance and risk": [
        (
            "Wealth / ending wealth",
            "Account value after deposits, market moves and trading costs. Subtract total deposits to find the dollar gain or loss in this model with no withdrawals.",
            "capital saldo patrimonio",
        ),
        (
            "Wealth gap / vs fixed",
            "Selected balance minus the Fixed mix balance on the same day. A gap of −20 USD means the strategy finished 20 dollars behind, even if both made money.",
            "diferencia",
        ),
        (
            "Time-weighted return (TWR)",
            "Compound the growth factors between cash flows to measure strategy performance after trading costs. Gains of 10% followed by losses of 10% give 1.10 × 0.90 − 1 = −1%.",
            "rentabilidad rendimiento retorno ponderada tiempo",
        ),
        (
            "Growth of one dollar",
            "The cumulative growth factor after costs, with new cash stripped out. A value of 1.20 means a 20% cumulative time-weighted return.",
            "growth of 1 index crecimiento",
        ),
        (
            "CAGR",
            "Compound annual growth rate. The constant yearly return that would produce the observed growth of one dollar. A 21% gain over two years corresponds to 10% per year.",
            "annualized anualizada compuesta",
        ),
        (
            "Money-weighted return (IRR)",
            "The rate that reconciles dated deposits and withdrawals with the ending balance. It depends on how much money was invested when returns occurred. The app reports TWR and balances instead.",
            "xirr tir dinero",
        ),
        (
            "Drawdown / max drawdown",
            "Loss relative to the previous high of the growth index, including its initial value of one. A fall from 120 to 90 is −25%. Max drawdown is the deepest such loss in the period.",
            "caída pérdida máxima",
        ),
        (
            "Drawdown relief",
            "Combined max drawdown minus the fixed one. Moving from −30% to −28% gives +2 pp of relief. The worst days can differ across strategies.",
            "alivio",
        ),
        (
            "Trough / recovered",
            "The trough is the date of the deepest drawdown. Recovered is the first subsequent return to that previous high. Open means the recovery was still incomplete at the window end.",
            "recuperación mínimo",
        ),
        (
            "Volatility",
            "In the results table this is the annualized standard deviation of daily portfolio returns, excluding the opening purchase. A smooth decline can have low volatility and still cause a loss.",
            "riesgo volatilidad",
        ),
    ],
    "Research and data": [
        (
            "Backtest",
            "Replay rules on historical prices under explicit assumptions. The result is hypothetical. Actual fills, taxes and the data available at the time can differ.",
            "simulación histórico",
        ),
        (
            "Look-ahead bias",
            "Letting a decision depend on information that arrived later. Using the previous close reduces this risk, although today's adjusted data may include later corrections.",
            "anticipación sesgo futuro",
        ),
        (
            "Overfitting",
            "Trying many rules and keeping whichever performed best on the same history can reward luck. Freeze a specification before evaluating an untouched period.",
            "sobreajuste sample validation",
        ),
        (
            "Paired block bootstrap",
            "Resample stretches of daily strategy differences together to preserve some dependence between neighboring days. The app repeats this 2,000 times and reports the middle 95% of annualized mean differences.",
            "interval uncertainty confianza bloques",
        ),
        (
            "Includes zero",
            "When the interval crosses zero, the resampled results are compatible with no average advantage. An interval clear of zero still depends on the historical sample and the rules chosen.",
            "interval cero",
        ),
        (
            "Sensitivity",
            "Rerun the comparison after changing a single assumption. Sign changes under nearby costs, cutoffs or lags suggest that the conclusion depends on the setting.",
            "sensibilidad robustez",
        ),
        (
            "Adjusted close",
            "A closing price series adjusted for events such as distributions and stock splits. It helps compare returns across these events and can be revised later.",
            "tiingo cierre ajustado",
        ),
        (
            "Common close",
            "A session with usable traded prices for all eight funds. The date at the top is the latest such session accepted by the data checks.",
            "session cierre común",
        ),
        (
            "FRED",
            "The St. Louis Fed database supplies the five economic series in Signals. They are context only. Publication dates and revisions can differ from observation dates.",
            "macro datos",
        ),
        (
            "VIX",
            "An options-based measure of expected S&P 500 volatility over about 30 days. The stress rule uses realized SPY volatility from past returns.",
            "vixcls volatilidad implícita",
        ),
        (
            "High yield spread",
            "Extra yield on lower-rated US corporate bonds relative to a Treasury curve, adjusted for embedded options. A wider spread means investors demand more compensation.",
            "credito diferencial BAMLH0A0HYM2",
        ),
        (
            "10Y yield / 10Y minus 3M",
            "The first is the US ten-year Treasury yield. The second subtracts the three-month yield. A negative difference means short rates exceed long rates at those maturities.",
            "curva tipos T10Y3M DGS10",
        ),
        (
            "Financial conditions (NFCI)",
            "A Chicago Fed index of US financial conditions. Positive values indicate tighter conditions than average and negative values indicate looser ones.",
            "condiciones financieras",
        ),
    ],
}


def tokens(text):
    normalized = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(c for c in normalized if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", plain)


def lookup(query="", topic=None):
    """Prioritize titles and aliases over terms mentioned in other definitions."""
    words = tokens(query)
    matches = []
    for group, items in TERMS.items():
        if topic and group != topic:
            continue
        for title, meaning, aliases in items:
            names = tokens(title + " " + aliases)
            body = tokens(meaning)
            if all(any(t.startswith(w) for t in names + body) for w in words):
                score = sum(w in names for w in words) + sum(
                    w in tokens(title) for w in words
                )
                matches.append((-score, title, meaning, group))
    return [(title, meaning, group) for _, title, meaning, group in sorted(matches)]
