import streamlit as st
from lab.backtest import summarize
from lab.guide import guide, note
from lab.policy import ASSETS, COMBINED, FIXED
from lab.ui import cash, chart, default, mix, pp, section, status, title
from lab.windows import PERIODS, preset_window, trading_window

runs, ledgers = default()
fixed, model = runs[FIXED], runs[COMBINED]
stats, other = summarize(fixed), summarize(model)
delta = other["Ending wealth"] - stats["Ending wealth"]
dd = other["Max drawdown"] - stats["Max drawdown"]
latest = ledgers[COMBINED].iloc[-1]
weights = latest[list(ASSETS)].astype(float).to_numpy()
title(
    "Portfolio overview · The Bogle approach",
    "Can signals improve a simple index portfolio?",
    "John C. Bogle championed broad diversification, low costs and the discipline to stay invested. "
    "We use a fixed 80/20 portfolio to test whether reacting to market stress and tech leadership is worth the extra trading.",
)
guide("Overview")
if abs(delta) < 0.5:
    impact = "The difference between the two balances is less than fifty cents."
else:
    direction = "ahead of" if delta > 0 else "behind"
    impact = f"With the same deposits, the two rules finished {cash(abs(delta))} {direction} the fixed mix after costs."
st.html(f"""<div class="pair"><div class="panel hero">
<div class="topline"><span class="label">Bogle-inspired plan</span><span class="tag">Fixed mix</span></div>
{mix()}<div class="note">The plan keeps the same targets through market swings. We chose the 80/20 split for this experiment.</div></div>
<div class="panel"><div class="topline"><span class="label">Our experiment · Stress + tech</span><span class="tag">{fixed.index[0]:%b %Y} – {fixed.index[-1]:%b %Y}</span></div>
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
        "Choose a period or drag a rectangle to zoom. Double-click to reset the zoom. "
        "The figures above cover the full history.",
    )
    views, ranges = st.columns([3, 1], vertical_alignment="center")
    option = views.radio(
        "History view",
        ["Wealth", "Wealth gap", "Drawdown", "Growth of $1"],
        horizontal=True,
        label_visibility="collapsed",
        key="history_view",
    )
    period = ranges.selectbox(
        "Chart period",
        PERIODS,
        key="history_period",
        label_visibility="collapsed",
        format_func=lambda value: {"All": "Full history", "Custom": "Custom range"}.get(
            value, value
        ),
    )
    if period == "Custom":
        first, last = preset_window(fixed.index, "All")
        left, right = st.slider(
            "Chart range",
            min_value=first,
            max_value=last,
            value=(first, last),
            format="DD MMM YYYY",
            key="history_range",
        )
        # At the first close only the following session can supply the second point.
        start, end = trading_window(
            fixed.index, left, max(right, fixed.index[1].date())
        )
        if (start, end) != (left, right):
            st.caption(
                "Range adjusted to available closes. The chart needs at least two sessions."
            )
    else:
        start, end = preset_window(fixed.index, period)

    # Slice the existing paths. Earlier holdings, high-water marks and costs carry over.
    window = {k: runs[k].loc[start:end] for k in (FIXED, COMBINED)}
    explanation = {
        "Wealth": "Balances include deposits. Growth of $1 strips out new cash.",
        "Wealth gap": "Above zero, Stress + tech is ahead of Fixed mix. Below zero, it trails.",
        "Drawdown": "Each line measures the loss from its own prior high, even if the peak is outside this view.",
        "Growth of $1": f"Each dollar starts in {fixed.index[0]:%b %Y}. A level of 1.50 means a 50% gain after costs.",
    }[option]
    st.caption(f"{start:%d %b %Y} – {end:%d %b %Y}  ·  {explanation}")
    if option == "Wealth gap":
        gap = window[COMBINED].wealth - window[FIXED].wealth
        show_zero = period == "All" or gap.min() <= 0 <= gap.max()
        chart(
            {"Stress + tech minus fixed": gap},
            "$,.2f",
            shaded=show_zero,
            threshold=0 if show_zero else None,
            interactive=True,
        )
    else:
        field, fmt = {
            "Drawdown": ("drawdown", ".2%"),
            "Growth of $1": ("index", "$.3f"),
        }.get(option, ("wealth", "$,.0f"))
        chart({k: path[field] for k, path in window.items()}, fmt, interactive=True)
    st.caption(
        f"Full plan · USD 1,000 initially + USD 250 twice monthly · {cash(fixed.flow.sum())} deposited in total · 5 bp per dollar traded · Pre-tax"
    )
    if period != "All":
        st.page_link(
            "pages/03_Portfolio_Actions_Backtest.py",
            label="This view keeps earlier holdings. Start a new simulation in Backtest →",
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
if st.button(
    "Explore Bogle’s philosophy and the cost of investing →",
    type="tertiary",
    key="open_bogle",
):
    st.session_state["show_bogle"] = True
    st.switch_page("pages/04_Learn_Glossary.py")
st.page_link(
    "pages/03_Portfolio_Actions_Backtest.py",
    label="Explore costs, sensitivity and historical decisions →",
)
