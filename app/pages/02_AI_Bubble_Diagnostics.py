import pandas as pd
import streamlit as st
from lab.audit import JOURNAL
from lab.market import macro_snapshot
from lab.policy import COMBINED, features
from lab.ui import chart, default, section, snapshot, stats, status, title

title(
    "Market diagnostics",
    "Stress and tech leadership",
    "These are relative market readings. They cannot establish that AI is overvalued or estimate the probability of a crash.",
)
market = snapshot()
x = features(market.prices)
row = x.iloc[-1]
status()
horizon = st.radio("History", ["1 year", "3 years", "All"], index=1, horizontal=True)
window = x.tail({"1 year": 252, "3 years": 756}.get(horizon, len(x))).loc["2012":]
with st.container(border=True):
    section(
        "Do volatility and losses coincide?",
        "The defensive rule requires both a volatility rank of P90 or higher and a decline of at least 8% from the trailing 252-session high.",
    )
    stats(
        [
            ("SPY decline", f"{row.drawdown:.1%}", "From rolling high"),
            ("Realized volatility", f"{row.volatility:.1%}", "21 sessions, annualized"),
            ("Volatility rank", f"P{100 * row.vol_rank:.1f}", "Trailing distribution"),
        ]
    )
    chart(
        {"Volatility rank": window.vol_rank},
        ".0%",
        height=210,
        shaded=True,
        threshold=0.9,
    )
    st.caption("Volatility rank · dotted line at P90")
    chart(
        {"Distance from peak": window.drawdown},
        ".0%",
        height=195,
        shaded=True,
        threshold=-0.08,
    )
    st.caption("SPY decline · dotted line at −8%")
with st.container(border=True):
    section(
        "How narrow is market leadership?",
        "Each ratio measures relative performance over 126 sessions. At least two of the three ranks must reach P90 to count a day.",
    )
    bars = ""
    for field, name, ratio in [
        ("growth", "Nasdaq-100", "QQQ / SPY"),
        ("chips", "Semiconductors", "SOXX / SPY"),
        ("breadth", "Cap vs equal weight", "SPY / RSP"),
    ]:
        pct = row[field + "_rank"]
        bars += f'<div class="bars"><div class="row"><b>{name}</b><span>{row[field]:+.1%} &nbsp; · &nbsp; P{100 * pct:.1f}</span></div><div class="bar"><i style="width:{pct:.3%}"></i></div><div class="note">{ratio}</div></div>'
    st.html(bars)
    chart(
        {"Median rank": window.tech_rank}, ".0%", height=245, shaded=True, threshold=0.9
    )
    st.caption(
        "Median percentile across three overlapping proxies. The ranks are descriptive and the inputs are correlated."
    )
section("What the last decision knew")
last = default()[1][COMBINED].iloc[-1]
st.write(
    f"The {last.name:%d %B %Y} target used data through {last.observed:%d %B %Y}. Stress met both conditions on {int(last.stress_days)} of seven closes. Tech leadership met its condition on {int(last.tech_days)} of seven."
)
section(
    "Macro context",
    "Observation dates can precede publication. These revised FRED series do not enter targets or simulations.",
)
macro = macro_snapshot(market.prices.index[-1]).rename(
    columns={"Age": "Days since observation"}
)
macro["Units"] = ["Index", "Percentage points", "Percentage points", "Percent", "Index"]
st.dataframe(macro, hide_index=True, use_container_width=True)
st.download_button(
    "Download daily signals", x.loc["2012":].to_csv(), "daily-signals.csv", "text/csv"
)

section(
    "Recorded observations",
    "The scheduled job saves the first successful observation for each new close. Historical values above are reconstructed and can change after vendor revisions.",
)
if JOURNAL.exists():
    log = pd.read_csv(JOURNAL)
    st.dataframe(
        log[["close_date", "captured_utc", "stress_on", "tech_on", "last_review"]]
        .tail(10)
        .iloc[::-1],
        hide_index=True,
        use_container_width=True,
    )
    st.download_button(
        "Download observation log", JOURNAL.read_bytes(), "observations.csv", "text/csv"
    )
    st.caption(
        "The if_review columns show conditional targets if the next session were a review. They are hypothetical. Use the UTC capture time to check what was available before a given trade."
    )
else:
    st.caption(
        "The observation log begins with the next successful refresh. Historical observations will not be backfilled."
    )
