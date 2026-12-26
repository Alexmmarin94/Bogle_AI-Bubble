from dataclasses import replace

import pandas as pd
import streamlit as st
from lab.backtest import (
    NO_SALES,
    REBALANCE,
    SPLIT,
    Plan,
    average_mix_check,
    coincident,
    paired_interval,
    scenario_paths,
    summarize,
)
from lab.date_controls import investment_window
from lab.guide import guide, note
from lab.market import fingerprint
from lab.policy import ASSETS, COMBINED, FIXED, STRESS, WORLD, Policy
from lab.ui import cash, chart, pp, result, section, snapshot, stats, table, title

title(
    "Backtest",
    "Compare portfolio strategies",
    "See what the same deposits would have earned under different investment rules. All periods end at a confirmed market close.",
)
guide("Backtest")
market = snapshot()
with st.container(border=True):
    dates = investment_window(market.prices.index)
    st.caption(
        f"Quick periods end on {market.prices.index[-1]:%d %b %Y}, the latest common close. Both dates are inclusive."
    )
with st.expander("Cash flows, trading costs and signal settings"):
    a, b, c = st.columns(3)
    initial = a.number_input(
        "Initial USD",
        1.0,
        1e10,
        1000.0,
        step=100.0,
        help="Cash invested at the first closing price in your selected period.",
    )
    contribution = b.number_input(
        "USD on the 1st & 15th",
        0.0,
        1e8,
        250.0,
        step=50.0,
        help="Amount per review. If the date is a holiday or weekend, use the next common close. Set to zero for a single initial investment.",
    )
    sales = (
        c.selectbox(
            "Matched strategies",
            ["Full rebalance", "Contributions only"],
            help="Apply the same selling policy to Fixed mix, Stress only and Stress + tech to separate the effects of their targets.",
        )
        == "Full rebalance"
    )
    a, b, c = st.columns(3)
    bps = a.number_input(
        "Trading cost · bp",
        0.0,
        100.0,
        5.0,
        step=1.0,
        help="5 basis points means USD 0.50 on each USD 1,000 bought or sold. Actual costs may differ.",
    )
    lag = b.selectbox(
        "Lag · sessions",
        [1, 2, 5],
        help="Number of market sessions between the closing signal and the simulated trade. A longer delay tests how quickly the signal loses value.",
    )
    threshold = c.selectbox(
        "Percentile cutoff",
        [85, 90, 95],
        index=1,
        help="A cutoff of 90 requires a rank near the top tenth. This applies to volatility and tech in this backtest only. Signals uses the default P90.",
    )
    st.caption(
        "A deposit scheduled on the first day is added to the initial investment. Signals use earlier closes. New investment dates restart holdings and preserve earlier signal history."
    )
plan = Plan(initial, contribution, bps, sales)
policy = Policy(threshold / 100, lag)
stamp = fingerprint()
runs, ledgers = result(stamp, plan, policy, *dates)
fixed = runs[FIXED]
paths = scenario_paths(market.prices, runs, ledgers, plan)
mode = "Full rebalance" if sales else "Contributions only"
other = NO_SALES if sales else REBALANCE
metrics = {k: summarize(v) for k, v in runs.items()}
st.caption(
    f"{fixed.index[0]:%d %b %Y} – {fixed.index[-1]:%d %b %Y}  ·  {len(fixed):,} common sessions  ·  {cash(fixed.flow.sum())} deposited  ·  {mode}  ·  {bps:g} bp  ·  USD, pre-tax"
)
stats(
    [
        ("Fixed mix", cash(metrics[FIXED]["Ending wealth"], 2), "Ending wealth"),
        (
            "Stress effect",
            cash(metrics[STRESS]["Ending wealth"] - metrics[FIXED]["Ending wealth"], 2),
            "Stress only − fixed",
        ),
        (
            "Tech effect",
            cash(
                metrics[COMBINED]["Ending wealth"] - metrics[STRESS]["Ending wealth"], 2
            ),
            "Combined − stress only",
        ),
        (
            "Drawdown relief",
            pp(metrics[COMBINED]["Max drawdown"] - metrics[FIXED]["Max drawdown"]),
            "Combined − fixed",
        ),
    ]
)
note(
    "Reading the four numbers.",
    f"The fixed balance plus both dollar effects gives {cash(metrics[COMBINED]['Ending wealth'], 2)} for Stress + tech, subject to rounding. Positive drawdown relief means a smaller worst loss. Each comparison uses the same deposits.",
)
with st.container(border=True):
    section(
        "Portfolio paths",
        "Drag a rectangle to zoom. Double-click to reset. Use the date controls above to recalculate the whole simulation.",
    )
    view = st.radio(
        "Chart",
        [
            "Return (TWR)",
            "Wealth",
            "Growth of $1",
            "Drawdown",
            "Gap vs fixed",
            "Equity weight",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )
    options = [WORLD, SPLIT, FIXED, STRESS, COMBINED, other]
    with st.expander("Choose strategies and see how they trade"):
        selected = st.multiselect("Visible strategies", options, default=options)
        st.markdown(f"""
- **VT equity** invests everything in global equities. It has a different risk budget.
- **Fixed split** buys VTI, VXUS and BND with 56%, 24% and 20% of each deposit. Existing holdings drift.
- **Fixed mix** targets 56/24/20 for the whole account. The selected policy is {mode.lower()} for this and the next two strategies.
- **Stress only** can raise the bond target from 20% toward 25% when markets fall and volatility is unusually high.
- **Stress + tech** also shifts up to 1.5 points of the desired US allocation toward international stocks when tech leadership persists.
- **{other}** applies the same combined targets with the other execution policy. The no-sales policy directs deposits toward underweight funds.
""")
    visible = {k: paths[k] for k in selected}
    if not visible:
        st.info("Select a strategy above to display its path.")
    else:
        if view == "Gap vs fixed":
            ys = {k: v.wealth - fixed.wealth for k, v in visible.items()}
            fmt = "$,.2f"
        elif view == "Equity weight":
            ys = {k: 1 - v.BND if k != WORLD else v.VT for k, v in visible.items()}
            fmt = ".2%"
        elif view == "Growth of $1":
            ys = {k: v["index"] for k, v in visible.items()}
            fmt = "$.4f"
        elif view == "Return (TWR)":
            ys = {k: v["index"] - 1 for k, v in visible.items()}
            fmt = ".2%"
        else:
            field, fmt = (
                ("wealth", "$,.2f") if view == "Wealth" else ("drawdown", ".2%")
            )
            ys = {k: v[field] for k, v in visible.items()}
        st.caption(
            {
                "Return (TWR)": "Cumulative time-weighted return after trading costs. Deposits do not count as gains. Choose Wealth for account balances or Gap vs fixed for small differences.",
                "Wealth": "Account balances include deposits. An upward step can come from new money. Use Return (TWR) to see the strategy's performance.",
                "Growth of $1": "Each line compounds returns after costs. A level of 1.20 means a gain of 20%, excluding the effect of deposits.",
                "Drawdown": "Each curve measures losses from its own prior high, adjusted for deposits. A deeper dip means a larger loss. Returning to zero marks a recovery.",
                "Gap vs fixed": "Dollar difference from Fixed mix. Positive means ahead at that date. A line on zero has the same balance as the reference.",
                "Equity weight": "Actual percentage in stocks after each close. The remaining share is bonds. VT holds stocks only. Market moves and the trading policy can move actual weights away from targets.",
            }[view]
        )
        chart(ys, fmt, height=425, interactive=True)
        for group in coincident(ys):
            st.caption("Same line throughout this window  ·  " + "  =  ".join(group))
        table(visible, reference=fixed)
        st.caption(
            "Wealth includes deposits. Return (TWR) and drawdown remove their effect. The table covers the investment period, including dates outside a chart zoom. Annualized figures require one year."
        )
        with st.expander("How to read the performance table"):
            st.markdown("""
- **Ending wealth** includes all deposits. **vs fixed** subtracts the ending balance of Fixed mix. The best percentage return can have a lower final balance if more money was invested during weaker periods.
- **TWR** compounds the strategy's returns. **CAGR** expresses that growth as a constant annual rate. **Volatility** measures the size of daily fluctuations on an annual scale.
- **Max drawdown** is the worst loss from a prior peak. **Trough** dates the low. **Recovered** gives the first return to that peak, or Open if the window ended first.
- **Sales / year** measures how much of the portfolio was sold each year on average. **Costs** adds up all simulated charges on purchases and sales.
""")
with st.container(border=True):
    section(
        "What did the signals add?",
        f"Dollar difference from Fixed mix · {mode.lower()} · same deposits and cost rate. The zero line represents the fixed portfolio.",
    )
    gaps = {k: runs[k].wealth - fixed.wealth for k in (STRESS, COMBINED)}
    current = ledgers[COMBINED].loc[fixed.index[0] : fixed.index[-1]]
    counts = {
        k: int(
            (
                ledgers[k].loc[current.index, list(ASSETS)]
                != ledgers[FIXED].loc[current.index, list(ASSETS)]
            )
            .any(axis=1)
            .sum()
        )
        for k in (STRESS, COMBINED)
    }
    if max(v.abs().max() for v in gaps.values()) < 1.0e-8:
        st.info(
            "All three matched strategies have the same wealth path for this period. There is no gap to plot."
        )
    else:
        chart(gaps, "$,.2f", height=245, interactive=True, threshold=0)
        if coincident(gaps):
            st.caption("Both signals produce the same wealth path in this period.")
    if len(current):
        st.caption(
            "  ·  ".join(
                f"{k} differed from the fixed target on {counts[k]} of {len(current)} reviews ({v.iloc[-1]:+,.2f} USD vs fixed at the end)"
                for k, v in gaps.items()
            )
            + "."
        )
    else:
        st.caption(
            "No review fell inside this period. All three started from the same weights."
        )
with st.expander("How much comes from changing weights over time?"):
    check = average_mix_check(market.prices.loc[fixed.index], ledgers[COMBINED], plan)
    if check is None:
        st.info("Select a period with at least two review dates.")
    else:
        mean, static = check
        st.write(
            "The static comparison uses the average combined targets across the selected review dates. Both portfolios have the same cash flows and trading policy."
        )
        st.caption(
            "In hindsight only · " + " / ".join(f"{k} {v:.2%}" for k, v in mean.items())
        )
        c = summarize(static)
        stats(
            [
                ("Static ending wealth", cash(c["Ending wealth"]), "Average targets"),
                (
                    "Timing difference",
                    cash(metrics[COMBINED]["Ending wealth"] - c["Ending wealth"]),
                    "Combined − static",
                ),
                (
                    "Drawdown relief",
                    pp(metrics[COMBINED]["Max drawdown"] - c["Max drawdown"]),
                    "Combined − static",
                ),
            ]
        )
        st.caption(
            "This comparison uses future information. It is an attribution diagnostic. It does not match realized risk or isolate a causal timing effect."
        )
section(
    "How uncertain is the difference?",
    "Would the average advantage still appear if stretches of market history occurred in another order? We sample blocks of days with replacement, keeping strategies paired on the same dates.",
)
block = st.select_slider(
    "Block size in sessions",
    options=[21, 63, 126],
    value=63,
    help="A longer block keeps more consecutive days together but leaves fewer distinct episodes to learn from. Try all three to check stability.",
)
rows = []
for first, second in [(STRESS, FIXED), (COMBINED, STRESS), (COMBINED, FIXED)]:
    bounds = paired_interval(runs[first], runs[second], block)
    if bounds is not None:
        mean, low, high = bounds
        rows.append(
            {
                "Contrast": f"{first} − {second}",
                "Difference": f"{mean * 10000:+.2f} bp",
                "Lower": f"{low * 10000:+.2f} bp",
                "Upper": f"{high * 10000:+.2f} bp",
                "Includes zero": "Yes" if low <= 0 <= high else "No",
            }
        )
if rows:
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.write(
        "Read each row as the first strategy minus the second. The 95% block-bootstrap interval describes the annualized arithmetic mean of daily return differences. If it includes zero, the data are compatible with no average edge under these assumptions. CAGR measures a different quantity."
    )
    st.caption(
        "100 bp = 1 percentage point. 2,000 paired circular resamples. Serial dependence beyond a block, model selection, future regimes and unreleased information are outside these intervals. No adjustment for multiple comparisons."
    )
else:
    st.caption(
        f"The selected period is valid. Bootstrap intervals are hidden for samples shorter than {max(504, 8 * block)} returns."
    )
with st.expander("Sensitivity to assumptions"):
    st.write(
        "Change one assumption at a time. Every row compares both rules to a matching fixed mix. This is a robustness check on the same history."
    )
    scenario_key = (stamp, plan, policy, dates)
    st.caption(
        "Watch for a gap that changes sign as costs, lag or thresholds move. That makes a conclusion more dependent on the chosen inputs. All rows reuse this historical period."
    )
    if st.button("Run sensitivity analysis", key="run_sensitivity"):
        st.session_state["sensitivity"] = scenario_key
    if st.session_state.get("sensitivity") == scenario_key:
        cases = [("Selected settings", plan, policy)]
        cases += [
            (f"{bp} bp cost", replace(plan, bps=bp), policy)
            for bp in (0, 5, 20)
            if bp != plan.bps
        ]
        cases += [
            (f"P{q} cutoff", plan, replace(policy, percentile=q / 100))
            for q in (85, 90, 95)
            if q != threshold
        ]
        cases += [
            (f"{d} session lag", plan, replace(policy, lag=d))
            for d in (1, 2, 5)
            if d != lag
        ]
        cases += [
            (
                "Contributions only" if sales else "Full rebalance",
                replace(plan, sales=not sales),
                policy,
            )
        ]
        tests = []
        with st.spinner("Replaying matched portfolios…"):
            for name, account, rule in cases:
                sims, _ = result(stamp, account, rule, *dates)
                a, b = (summarize(sims[k]) for k in (COMBINED, FIXED))
                tests.append(
                    {
                        "Setting": name,
                        "Wealth gap": cash(a["Ending wealth"] - b["Ending wealth"]),
                        "CAGR gap": pp(a["CAGR"] - b["CAGR"]),
                        "Drawdown relief": pp(a["Max drawdown"] - b["Max drawdown"]),
                        "Cost gap": cash(a["Costs"] - b["Costs"]),
                    }
                )
        st.dataframe(pd.DataFrame(tests), hide_index=True, use_container_width=True)
section(
    "Decision audit",
    "Select a review to trace the earlier signal into a target. Compare Stress + tech with Combined after trades to see whether the trades reached those weights.",
)
ledger = ledgers[COMBINED].loc[fixed.index[0] : fixed.index[-1]].copy()
if len(ledger):
    decision = st.selectbox(
        "Execution date",
        list(ledger.index[::-1]),
        format_func=lambda d: d.strftime("%d %b %Y"),
    )
    row = ledger.loc[decision]
    if row.ready:
        st.caption(
            f"At the selected P{threshold} cutoff and {lag}-session lag, stress was {'confirmed' if row.stress_on else 'inactive'} and tech was {'confirmed' if row.tech_on else 'inactive'}. Each needs at least five qualifying closes out of seven, including the observation day. A target can take several reviews to unwind."
        )
        st.write(
            f"Observed on {row.observed:%d %b %Y} · Stress {int(row.stress_days)}/7 · Tech {int(row.tech_days)}/7 · Volatility P{100 * row.vol_rank:.1f} · Market decline {row.drawdown:.1%} · Tech P{100 * row.tech_rank:.1f}"
        )
    else:
        st.info("Warm-up period. All three portfolios use the fixed mix.")
    out = pd.DataFrame(
        {k: ledgers[k].loc[decision, list(ASSETS)].astype(float) for k in ledgers}
    )
    out["Combined after trades"] = runs[COMBINED].loc[decision, list(ASSETS)]
    st.dataframe(out.map(lambda v: f"{v:.2%}"), use_container_width=True)
    full_ledger = pd.concat(
        {k: l.loc[ledger.index] for k, l in ledgers.items()},
        names=["strategy", "execution"],
    ).reset_index()
    st.download_button(
        "Download decisions",
        full_ledger.to_csv(index=False),
        "decisions.csv",
        "text/csv",
    )
else:
    st.info(
        "There were no scheduled executions in this window. Only the initial deposit was invested."
    )
st.caption(
    "Daily accounting contains all six strategies, including hidden lines, with balances, deposits, costs, weights and returns. In the CSV, 0.05 represents 5% for returns and weights."
)
daily = pd.concat(paths, names=["strategy", "date"]).reset_index()
daily = daily.assign(
    cost_bps=bps,
    allow_sales=daily["strategy"].map(
        {
            WORLD: False,
            SPLIT: False,
            FIXED: sales,
            STRESS: sales,
            COMBINED: sales,
            other: not sales,
        }
    ),
    lag_sessions=lag,
    cutoff=threshold / 100,
)
st.download_button(
    "Download daily accounting",
    daily.to_csv(index=False),
    "portfolio-paths.csv",
    "text/csv",
)
