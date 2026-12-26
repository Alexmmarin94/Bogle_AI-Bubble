from dataclasses import replace

import pandas as pd
import streamlit as st
from lab.backtest import Plan, average_mix_check, paired_interval, summarize
from lab.market import START, fingerprint
from lab.policy import ASSETS, COMBINED, FIXED, STRESS, WORLD, Policy
from lab.ui import cash, chart, pp, result, section, snapshot, stats, table, title

title(
    "Backtest",
    "Do the rules earn their cost?",
    "All strategies use the same deposits, dates and fee schedule. Compare the stress rule with the fixed mix, then isolate the incremental effect of tech leadership.",
)
market = snapshot()
limit = market.prices.index[-1].date()
with st.container(border=True):
    a, b, c = st.columns([1.5, 1, 1])
    dates = a.date_input(
        "Investment period",
        (START.date(), limit),
        min_value=START.date(),
        max_value=limit,
        format="DD/MM/YYYY",
    )
    initial = b.number_input("Initial USD", 1.0, 1e10, 1000.0, step=100.0)
    contribution = c.number_input("USD on the 1st & 15th", 0.0, 1e8, 250.0, step=50.0)
    a, b, c, d = st.columns([1.5, 1, 1, 1])
    sales = (
        a.selectbox("Execution", ["Full rebalance", "Contributions only"])
        == "Full rebalance"
    )
    bps = b.number_input("Trading cost · bp", 0.0, 100.0, 5.0, step=1.0)
    lag = c.selectbox("Lag · sessions", [1, 2, 5])
    threshold = d.selectbox("Percentile cutoff", [85, 90, 95], index=1)
    st.caption(
        "Start and end dates use traded sessions inside the selected window. A scheduled contribution on the first day is added to the initial investment. Orders use earlier signals."
    )
if len(dates) != 2 or len(market.prices.loc[str(dates[0]) : str(dates[-1])]) < 2:
    st.info("Select a period with at least two trading days.")
    st.stop()
plan = Plan(initial, contribution, bps, sales)
policy = Policy(threshold / 100, lag)
stamp = fingerprint()
runs, ledgers = result(stamp, plan, policy, *dates)
fixed = runs[FIXED]
metrics = {k: summarize(v) for k, v in runs.items()}
st.caption(
    f"{fixed.index[0]:%d %b %Y} – {fixed.index[-1]:%d %b %Y}  ·  {len(fixed):,} common sessions  ·  {cash(fixed.flow.sum())} deposited  ·  USD, nominal, before tax"
)
stats(
    [
        ("Fixed mix", cash(metrics[FIXED]["Ending wealth"]), "Ending wealth"),
        (
            "Stress effect",
            cash(metrics[STRESS]["Ending wealth"] - metrics[FIXED]["Ending wealth"]),
            "Stress only − fixed",
        ),
        (
            "Tech effect",
            cash(metrics[COMBINED]["Ending wealth"] - metrics[STRESS]["Ending wealth"]),
            "Combined − stress only",
        ),
        (
            "Drawdown relief",
            pp(metrics[COMBINED]["Max drawdown"] - metrics[FIXED]["Max drawdown"]),
            "Combined − fixed",
        ),
    ]
)
with st.container(border=True):
    a, b = st.columns([3, 1])
    view = a.radio(
        "Chart",
        ["Growth of $1", "Drawdown", "Wealth", "Gap vs fixed", "Equity weight"],
        horizontal=True,
        label_visibility="collapsed",
    )
    include = b.checkbox("Include VT", value=False)
    visible = {k: v for k, v in runs.items() if include or k != WORLD}
    if view == "Gap vs fixed":
        chart(
            {k: v.wealth - fixed.wealth for k, v in visible.items() if k != FIXED},
            "$,.0f",
            threshold=0,
        )
    elif view == "Equity weight":
        chart({k: 1 - v.BND if k != WORLD else v.VT for k, v in visible.items()}, ".0%")
    else:
        field, fmt = {
            "Growth of $1": ("index", "$.2f"),
            "Drawdown": ("drawdown", ".1%"),
            "Wealth": ("wealth", "$,.0f"),
        }[view]
        chart({k: v[field] for k, v in visible.items()}, fmt)
    table(visible)
    st.caption(
        "TWR removes deposits. Wealth includes them. Sales / year sums the fraction sold at each rebalance and divides by elapsed years. VT is an all-equity reference with a different risk budget. Annualized figures require one year."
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
    "Paired 95% block-bootstrap intervals for the annualized arithmetic mean of daily return differences. These estimates are conditional on this history and differ from CAGR.",
)
block = st.select_slider("Block size in sessions", options=[21, 63, 126], value=63)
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
    st.caption(
        "100 bp = 1 percentage point. 2,000 paired circular resamples. Serial dependence beyond a block, model selection, future regimes and unreleased information are outside these intervals. No adjustment for multiple comparisons."
    )
else:
    st.info(
        f"Intervals require at least {max(504, 8 * block)} return observations. Try a longer window or shorter blocks."
    )
with st.expander("Sensitivity to assumptions"):
    st.write(
        "Change one assumption at a time. Every row compares both rules to a matching fixed mix. This is a robustness check on the same history."
    )
    scenario_key = (stamp, plan, policy, dates)
    if st.button("Run sensitivity analysis"):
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
    "Targets are set twice monthly. Actual weights drift with returns and may diverge further when sales are disabled.",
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
daily = pd.concat(runs, names=["strategy", "date"]).reset_index()
daily = daily.assign(
    cost_bps=bps, allow_sales=sales, lag_sessions=lag, cutoff=threshold / 100
)
st.download_button(
    "Download daily accounting",
    daily.to_csv(index=False),
    "portfolio-paths.csv",
    "text/csv",
)
