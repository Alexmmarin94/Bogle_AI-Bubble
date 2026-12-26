import streamlit as st
from lab.backtest import summarize
from lab.policy import ASSETS, COMBINED, FIXED
from lab.ui import cash, chart, default, mix, pp, section, status, title

runs, ledgers = default()
fixed, model = runs[FIXED], runs[COMBINED]
stats, other = summarize(fixed), summarize(model)
delta = other["Ending wealth"] - stats["Ending wealth"]
dd = other["Max drawdown"] - stats["Max drawdown"]
latest = ledgers[COMBINED].iloc[-1]
weights = latest[list(ASSETS)].astype(float).to_numpy()
title(
    "Portfolio overview",
    "What did the signals change?",
    "Compare a fixed 80/20 portfolio with two experimental rules for market stress and tech leadership.",
)
st.html(f"""<div class="pair"><div class="panel hero">
<div class="topline"><span class="label">Strategic allocation</span><span class="tag">Fixed mix</span></div>
{mix()}<div class="note">The reference keeps 70% of its stock allocation in the US.</div></div>
<div class="panel"><div class="topline"><span class="label">Impact of both rules</span><span class="tag">{fixed.index[0]:%b %Y} – {fixed.index[-1]:%b %Y}</span></div>
<div class="impact">{cash(delta)}</div>
<div class="copy">Difference in ending wealth versus the fixed mix, after simulated trading costs.</div>
<div class="readout"><div><div class="label">Drawdown relief</div><div class="num">{pp(dd)}</div></div>
<div><div class="label">Change in CAGR</div><div class="num">{pp(other["CAGR"] - stats["CAGR"])}</div></div></div></div></div>""")
with st.container(border=True):
    section(
        "Portfolio history",
        "Same deposits and twice-monthly rebalancing for both portfolios. Use the gap view to see small differences.",
    )
    option = st.radio(
        "History view",
        ["Wealth", "Wealth gap", "Drawdown", "Growth of $1"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if option == "Wealth gap":
        chart(
            {"Combined minus fixed": model.wealth - fixed.wealth},
            "$,.0f",
            shaded=True,
            threshold=0,
        )
    else:
        field, fmt = {
            "Drawdown": ("drawdown", ".0%"),
            "Growth of $1": ("index", "$.2f"),
        }.get(option, ("wealth", "$,.0f"))
        chart({k: runs[k][field] for k in (FIXED, COMBINED)}, fmt)
    st.caption(
        f"USD 1,000 initially + USD 250 twice monthly · {cash(fixed.flow.sum())} deposited in total · 5 bp per dollar traded · Pre-tax"
    )
section(
    "Latest observations",
    "Each condition must hold at the latest close and on at least five of the last seven sessions.",
)
status()
st.caption(
    f"Last simulated target · {latest.name:%d %b %Y} using {latest.observed:%d %b} data · "
    + "   /   ".join(f"{k} {v:.1%}" for k, v in zip(ASSETS, weights))
)
st.page_link(
    "pages/03_Portfolio_Actions_Backtest.py",
    label="Explore costs, sensitivity and historical decisions →",
)
