"""Progressive guide, experiments, terminology and the full research protocol."""

import pandas as pd
import streamlit as st
from lab.guide import note, reference
from lab.lessons import cash_example, confirmation_example, target_path
from lab.market import ASSETS, ROOT
from lab.ui import cash, mix, section, snapshot, stats, title

title(
    "Learn & glossary",
    "How does this portfolio work?",
    "Start with a three-fund portfolio. Follow a signal into a trade, then see how identical returns can leave you with different balances.",
)

lesson = st.radio(
    "Choose a lesson",
    ["Start here", "Rules lab", "Returns", "Glossary", "Method & data"],
    key="lesson",
    horizontal=True,
    label_visibility="collapsed",
)


def start():
    section(
        "What happens to 100 dollars?",
        "The fixed mix is the reference for every experiment. Imagine investing USD 100 before fees.",
    )
    st.html(f"""<div class="pair"><div class="panel hero">
    <div class="label">The fixed mix</div>{mix()}
    <div class="note">80 dollars in stocks × 70% in the US = 56 dollars in VTI.</div></div>
    <div class="panel"><div class="label">Why three funds?</div>
    <div class="maintext">Spread the exposure</div>
    <div class="copy">VTI and VXUS hold shares in companies across the US and the rest of the world. BND holds US bonds. Its prices can also fall, especially when yields rise.</div>
    <div class="readout"><div class="copy">The 80/20 mix sets a common level of stock exposure for the experiment. Your time horizon and ability to absorb losses may call for a different mix.</div></div></div></div>""")
    section(
        "Where should I start?",
        "Use these links for a first tour. Return here for the two experiments above.",
    )
    for page, label, action in [
        (
            "overview",
            "Overview",
            "Compare two portfolios with identical deposits. Try Wealth gap to see how far the two rules pulled ahead or fell behind.",
        ),
        (
            "01_Daily_Snapshot",
            "Portfolio",
            "Keep the sample balances and USD 250 deposit. Switch to Full rebalance. Watch how closing the gaps can require a sale.",
        ),
        (
            "02_AI_Bubble_Diagnostics",
            "Signals",
            "Read the two cards. Find which of the last seven closes qualified and check whether the most recent one did.",
        ),
        (
            "03_Portfolio_Actions_Backtest",
            "Backtest",
            "Pick 6M and compare Fixed mix with Stress only. If they overlap, check the review counts under the chart.",
        ),
    ]:
        left, right = st.columns([1, 4], vertical_alignment="center")
        left.page_link(f"pages/{page}.py", label=f"{label} →", use_container_width=True)
        right.write(action)
    note(
        "Try Rules lab next.",
        "Turn on both signals for one review. Can the bond weight jump straight from 20% to 25%?",
    )
    with st.expander("What makes the fixed portfolio a useful benchmark?"):
        st.markdown("""
Broad funds spread exposure across many securities. Rebalancing periodically brings the mix back toward its intended risk. For example, if stocks rise from 80 to 100 dollars while bonds stay at 20, the stock weight becomes 100 ÷ 120 = **83.33%**. To restore 80/20 at unchanged prices with no fees you could move 4 dollars from stocks to bonds, or add 5 dollars to bonds.

The tactical rules ask whether small departures from this simple approach improve outcomes after costs. VT holds global stocks with no dedicated bond allocation. Comparing VT with an 80/20 portfolio changes both the investments and the amount of equity risk.
""")


def rules():
    section(
        "1 · What counts as a signal?",
        "The two daily tests ask different questions. Both use the same seven-session confirmation rule.",
    )
    st.markdown("""
| Daily test | What must happen at the default settings? | Why test it? |
|---|---|---|
| Stress | SPY is at least 8% below its 252-session high **and** 21-session volatility ranks at P90 or above. | A loss accompanied by unusually large moves may warrant testing a smaller stock allocation. It can also precede a sharp recovery. |
| Tech leadership | At least two of QQQ/SPY, SOXX/SPY and SPY/RSP have 126-session relative returns at P90 or above. | Several measures of leadership might flag concentration. They share exposure to large US firms and can stay elevated for a long time. |
""")
    st.caption(
        "P90 means roughly the top tenth of the indicator's own recent history. A high reading cannot tell us whether AI is overpriced."
    )
    with st.container(border=True):
        pattern = st.radio(
            "Try seven closes, oldest first",
            [
                "Five hits including today",
                "Five hits before today",
                "Four hits including today",
            ],
            key="pattern",
            horizontal=True,
        )
        values = {
            "Five hits including today": "YYNYNYY",
            "Five hits before today": "YYYYNYN",
            "Four hits including today": "YNYNYNY",
        }[pattern]
        count, passed = confirmation_example(values)
        items = "".join(
            f'<div class="{"hit" if flag == "Y" else "miss"}"><small>{"Today" if i == 6 else f"Day {i + 1}"}</small><b>{"Hit" if flag == "Y" else "Miss"}</b></div>'
            for i, flag in enumerate(values)
        )
        st.html(f'<div class="sessions">{items}</div>')
        explanation = (
            "The latest close qualifies and the count reaches five."
            if passed
            else (
                "The latest close fails, even though five earlier sessions qualified."
                if values[-1] == "N"
                else "The latest close qualifies but the count falls short of five."
            )
        )
        note(f"{'Confirmed' if passed else 'Inactive'} · {count} of 7.", explanation)
        st.caption(
            "Requiring persistence filters out isolated moves but can delay a response. These examples apply to either daily test."
        )
    section(
        "2 · How would the weights move?",
        "This separate exercise starts from 56/24/20. Pick already confirmed signals. After the selected reviews both switch off. The final three reviews show the return toward baseline.",
    )
    a, b = st.columns([1.5, 1])
    signals = a.selectbox(
        "Confirmed signals",
        ["Stress + tech", "Stress only", "Tech only", "Neither"],
        key="demo_signals",
    )
    span = b.slider("Reviews with these signals", 1, 5, 3, key="demo_reviews")
    weights = target_path(
        signals in ("Stress only", "Stress + tech"),
        signals in ("Tech only", "Stress + tech"),
        span,
    )
    df = pd.DataFrame(weights, columns=ASSETS)
    df.insert(
        0,
        "Review",
        ["Start"]
        + [f"{i} · {signals if i <= span else 'Both off'}" for i in range(1, len(df))],
    )
    df["All stocks"] = df.VTI + df.VXUS
    for name in [*ASSETS, "All stocks"]:
        df[name] = df[name].map(lambda v: f"{v:.1%}")
    st.dataframe(df, use_container_width=True, hide_index=True)
    note(
        "Read the first review.",
        f"From 20% bonds, the new BND target is {weights[1, 2]:.1%}. Out of every USD 1,000 the model now targets {cash(1000 * weights[1, 0])} in VTI, {cash(1000 * weights[1, 1])} in VXUS and {cash(1000 * weights[1, 2])} in BND, before costs.",
    )
    st.markdown("""
- **Stress** moves bonds toward 25%, taking weight from stocks. With the 2 percentage point limit per fund, 20% becomes 22%, then 24%, then 25% if stress persists.
- **Tech** aims to move 1.5 points of the total portfolio from US to international stocks. With tech alone, 56/24/20 becomes 54.5/25.5/20. The total stock weight stays unchanged.
- **Both together** give the bond move priority. At 22% bonds the desired US weight is 78% × 70% − 1.5 points = 53.1%. The step limit only allows 56% to fall to 54% at the first review. VXUS gets the remaining 24%.
""")
    with st.expander("Why these numbers? What could go wrong?"):
        st.markdown("""
**Time windows.** 21, 126 and 252 sessions roughly represent one month, six months and a year. A short volatility window reacts faster but fluctuates more. Ranks use up to 756 observations, roughly three years, so the benchmark itself changes over time.

**Thresholds.** The 8% loss and P90 filters focus attention on larger, less frequent moves. Requiring five of seven sessions including the latest adds persistence. These are design choices. The data do not establish that these exact values are optimal.

**Trade size.** The extra five points of bonds and 1.5-point regional shift deliberately keep changes small relative to 80/20. Limiting each fund to two points per review slows both entry and exit. It limits target changes, while actual trades also reflect price drift and deposits.

**Timing.** The 1st and 15th give every strategy the same review opportunities. Using an earlier close allows time to observe the signal. Try a longer lag in Backtest to see what the delay costs or saves.
""")
    st.page_link(
        "pages/02_AI_Bubble_Diagnostics.py", label="Inspect the latest real readings →"
    )


def returns():
    section(
        "How can the same return lead to different balances?",
        "Start with USD 1,000. Both paths have one gain of 10% and one loss of 10%. Only their order changes. These examples ignore costs and taxes.",
    )
    deposit = st.slider(
        "Deposit between the two periods · USD",
        0,
        3000,
        1000,
        step=100,
        key="demo_deposit",
    )
    first = cash_example(0.1, -0.1, deposit)
    second = cash_example(-0.1, 0.1, deposit)
    data = {
        "Stage": [
            "After period one",
            "After deposit",
            "Ending wealth",
            "Profit or loss",
            "Time-weighted return",
        ]
    }
    for name, result in [("Gain then loss", first), ("Loss then gain", second)]:
        data[name] = [cash(v) for v in result[:4]] + [f"{result[4]:.1%}"]
    st.dataframe(pd.DataFrame(data), hide_index=True, use_container_width=True)
    if deposit:
        note(
            f"Same TWR, {cash(second[2] - first[2])} apart.",
            f"The extra {cash(deposit)} loses 10% in the first path and earns 10% in the second. Set the deposit to zero and the difference disappears.",
        )
    else:
        note(
            "Both finish at USD 990.",
            "With no extra cash, the order of the two returns makes no difference to ending wealth. Move the slider to add a deposit.",
        )
    st.markdown("""
**Which number answers my question?** Wealth tells you how many dollars remain. Profit subtracts your deposits. Time-weighted return (TWR) measures the compounded performance of the investments after removing the effect of those deposits. Here both paths give **1.10 × 0.90 − 1 = −1%**. A personal annualized return would also need the dates and amounts of your cash flows.

**Why does a loss hurt more than an equal gain helps?** After falling from 100 to 80, you need to gain 20 on a base of 80 to recover. That is a **25%** gain after a **20%** drawdown. In Backtest, a drawdown marked Open has yet to regain its peak by the selected end date.
""")
    with st.expander("How to compare return, risk and trading costs"):
        st.markdown("""
1. **Check the period.** A 21% cumulative gain in two years is a 10% annual compound return (CAGR), because 1.10 × 1.10 = 1.21. Short periods show a dash for annualized metrics.
2. **Check the worst loss.** A strategy falling 18% against a reference falling 20% has 2 percentage points of drawdown relief. Check whether it also held fewer stocks on average.
3. **Check the cost assumption.** Five basis points means 0.05% of each amount traded. Selling USD 1,000 and buying USD 1,000 costs USD 1 in total. Rerun with different fees to see whether a small advantage survives.
4. **Check robustness.** Compare dates and neighboring assumptions. Picking the best rule after seeing all the results can overstate the evidence. A forward test fixes the rule before collecting new observations.
""")
    st.page_link(
        "pages/03_Portfolio_Actions_Backtest.py", label="Compare the six strategies →"
    )


def method():
    market = snapshot()
    section(
        "Research protocol",
        "The model uses the same rules for current targets and historical simulations. The history is retrospective and includes revised prices.",
    )
    stats(
        [
            (
                "Common history",
                f"{len(market.prices):,}",
                "Usable sessions, including warm-up",
            ),
            ("Zero-volume rows", str(market.excluded), "Excluded across funds"),
            ("Quality flags", str(len(market.alerts)), "Current input files"),
        ]
    )
    st.markdown(
        (ROOT / "content/learn/daily_state_tilts_and_indicators.md").read_text(
            encoding="utf-8"
        )
    )
    with st.expander("Sources for the finance lessons"):
        st.markdown("""
- [Investor.gov on allocation and diversification](https://www.investor.gov/introduction-investing/getting-started/asset-allocation) and [bond fund risks](https://www.investor.gov/introduction-investing/investing-basics/glossary/bond-funds-and-income-funds)
- [Vanguard on rebalancing with deposits and trades](https://investor.vanguard.com/investor-resources-education/portfolio-management/rebalancing-your-portfolio)
- [GIPS handbook on linking returns across cash flows](https://www.gipsstandards.org/wp-content/uploads/2021/04/gips-standards-handbook-firms.pdf#page=112)
- [CFA Institute on historical simulation](https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/backtesting-and-simulation) and [SBAI on overfitting](https://www.sbai.org/static/a7fc0b57-9c84-4b72-adae25e4bfae1be2/ARP-Backtesting.pdf)
- [Cboe on VIX](https://www.cboe.com/tradable_products/vix/faqs) and FRED definitions for [credit spreads](https://fred.stlouisfed.org/series/BAMLH0A0HYM2), [the yield curve](https://fred.stlouisfed.org/series/T10Y3M), [Treasury yields](https://fred.stlouisfed.org/series/DGS10) and [financial conditions](https://fred.stlouisfed.org/series/NFCI)

These references explain general concepts. The thresholds and allocation changes are research assumptions chosen for this app.
""")
    with st.expander("Archive · original introduction to passive investing"):
        st.caption(
            "Earlier background essay. Its references to other pages and market conditions belong to the original version."
        )
        st.markdown((ROOT / "content/learn/boglehead.md").read_text(encoding="utf-8"))


if lesson == "Start here":
    start()
elif lesson == "Rules lab":
    rules()
elif lesson == "Returns":
    returns()
elif lesson == "Glossary":
    reference("learn")
else:
    method()
