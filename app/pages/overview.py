import streamlit as st
from lab.backtest import summarize
from lab.guide import guide, note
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
    "Start with 80% stocks and 20% bonds. Would holding more bonds in stressed markets and moving some US stocks abroad during tech booms have helped?",
)
guide("Overview")
if abs(delta) < 0.5:
    impact = "The difference between the two balances is less than fifty cents."
else:
    direction = "ahead of" if delta > 0 else "behind"
    impact = f"With the same deposits, the two rules finished {cash(abs(delta))} {direction} the fixed mix after costs."
st.html(f"""<div class="pair"><div class="panel hero">
<div class="topline"><span class="label">Strategic allocation</span><span class="tag">Fixed mix</span></div>
{mix()}<div class="note">For every USD 100, the reference targets 56 in US stocks, 24 in international stocks and 20 in US bonds.</div></div>
<div class="panel"><div class="topline"><span class="label">Impact of both rules</span><span class="tag">{fixed.index[0]:%b %Y} – {fixed.index[-1]:%b %Y}</span></div>
<div class="impact">{cash(delta)}</div>
<div class="copy">{impact}</div>
<div class="readout"><div><div class="label">Drawdown relief</div><div class="num">{pp(dd)}</div></div>
<div><div class="label">Change in CAGR</div><div class="num">{pp(other["CAGR"] - stats["CAGR"])}</div></div></div></div></div>""")
note(
    "Risk and return.",
    f"The worst drop was {abs(stats['Max drawdown']):.2%} for Fixed mix and {abs(other['Max drawdown']):.2%} for Stress + tech. Annual compound growth (CAGR) was {stats['CAGR']:.2%} and {other['CAGR']:.2%}, respectively. The cards show the differences in percentage points (pp).",
)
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
    st.caption(
        {
            "Wealth": "Account value includes new deposits. Use Growth of $1 to see performance without that cash.",
            "Wealth gap": "Above zero, the two rules have more money than Fixed mix. Below zero, they have less.",
            "Drawdown": "Each line measures the fall from its own previous high, excluding deposits. Returning to zero means recovery.",
            "Growth of $1": "A value of 1.50 means a 50% gain after costs. Both paths strip out deposits.",
        }[option]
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
    "A signal needs five hits in seven sessions, including the latest close. Targets can change only at the two scheduled reviews each month.",
)
status()
st.caption(
    f"Last simulated target · {latest.name:%d %b %Y} using {latest.observed:%d %b} data · "
    + "   /   ".join(f"{k} {v:.1%}" for k, v in zip(ASSETS, weights))
)
st.page_link(
    "pages/04_Learn_Glossary.py",
    label="Learn how the rules work with two hands-on examples →",
)
st.page_link(
    "pages/03_Portfolio_Actions_Backtest.py",
    label="Explore costs, sensitivity and historical decisions →",
)
