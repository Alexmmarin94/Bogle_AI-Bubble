import pandas as pd
import streamlit as st
from lab.audit import JOURNAL
from lab.guide import guide, note
from lab.market import macro_snapshot
from lab.policy import ASSETS, COMBINED, features
from lab.ui import chart, default, section, snapshot, stats, status, title

title(
    "Market diagnostics",
    "Stress and tech leadership",
    "These are relative market readings. They cannot establish that AI is overvalued or estimate the probability of a crash.",
)
guide("Signals")
market = snapshot()
x = features(market.prices)
row = x.iloc[-1]
status()
section(
    "Which days counted?",
    "A hit means that day passed the test. Each signal needs five hits in seven sessions, including the last one. The two signals can be active independently.",
)
recent = x.tail(7)
for field, label in [("stress", "Market stress"), ("tech", "Tech leadership")]:
    cells = "".join(
        f'<div class="{"hit" if flag else "miss"}"><small>{date:%d %b}</small><b>{"Hit" if flag else "Miss"}</b></div>'
        for date, flag in recent[field].items()
    )
    st.html(
        f'<div class="label" style="margin-bottom:6px">{label}</div><div class="sessions">{cells}</div>'
    )
if not row.ready:
    st.info("The model is waiting for enough history to calculate both indicators.")
else:
    volatility_pass = row.vol_rank >= 0.9
    decline_pass = row.drawdown <= -0.08
    leaders = int((row[["growth_rank", "chips_rank", "breadth_rank"]] >= 0.9).sum())
    note(
        "At the latest close.",
        f"The volatility rank {'reached' if volatility_pass else 'fell short of'} P90. SPY {'met' if decline_pass else 'missed'} the 8% decline test. Stress needs both. For tech leadership, {leaders} of 3 ranks reached P90 and at least 2 are required.",
    )
horizon = st.radio(
    "History",
    ["1 year", "3 years", "All"],
    index=1,
    horizontal=True,
    help="This changes the chart window only. The cards and seven-session history always describe the latest data.",
)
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
    st.caption(
        "Above the dotted P90 line, recent volatility is in roughly the highest tenth of its own history. This rank is unrelated to the odds of a crash."
    )
    chart(
        {"Distance from peak": window.drawdown},
        ".0%",
        height=195,
        shaded=True,
        threshold=-0.08,
    )
    st.caption(
        "At or below the dotted line, SPY has fallen at least 8% from its rolling high. Confirmed stress moves the bond target toward 25%, up to 2 percentage points per review."
    )
with st.container(border=True):
    section(
        "How narrow is market leadership?",
        "Each ratio measures relative performance over 126 sessions. At least two of the three ranks must reach P90 to count a day.",
    )
    st.caption(
        "Read each row from left to right. The percentage is the change in the ratio. P and the bar show its rank in recent history. A negative return can still rank highly if most earlier readings were worse."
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
    with st.expander("Why these three ratios?"):
        st.markdown("""
- **QQQ / SPY** compares the Nasdaq-100 with the S&P 500. It captures more than technology alone.
- **SOXX / SPY** compares semiconductor stocks with the broad US large-company benchmark.
- **SPY / RSP** compares a size-weighted S&P 500 with its equal-weight version. When the largest companies lead, this ratio can rise.

The median is the middle of the three ranks. For P20, P92 and P98 it is P92, so the day qualifies. A confirmed reading moves the desired US weight down 1.5 percentage points in favor of international stocks, subject to the step limit.
""")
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
note(
    "Target at that review.",
    " · ".join(f"{k} {last[k]:.1%}" for k in ASSETS)
    + ". These are the scheduled targets used in Portfolio under Stress + tech. Holdings can drift between reviews.",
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
with st.expander("What do these five readings tell me?"):
    st.markdown("""
- **VIX** reflects expected S&P 500 volatility implied by options over roughly 30 days. The stress rule above looks at actual recent SPY moves.
- **High yield spread** measures how much extra yield investors demand on lower-rated US corporate bonds, adjusted for embedded options.
- **10Y minus 3M** compares long and short Treasury yields. A negative value means the shorter maturity pays a higher yield.
- **10Y yield** is the market yield on a ten-year US Treasury. Rising yields can lower the value of existing bonds.
- **Financial conditions** is the Chicago Fed index. Positive readings indicate tighter conditions than average.
""")
    st.caption(
        "Days since observation measures age relative to the market snapshot. Each series has its own update schedule."
    )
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
