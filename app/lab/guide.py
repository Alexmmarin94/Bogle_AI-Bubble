"""Small guides and in-place definitions that preserve the open experiment."""

import streamlit as st

from .glossary import TERMS, lookup

GUIDES = {
    "Overview": (
        "How to read the comparison",
        [
            "**Start with the plan.** Bogle’s approach uses broad index funds and a long holding period. Our example keeps 56 of every 100 dollars in US stocks, 24 in international stocks and 20 in bonds.",
            "**Check the trade-off.** Read the dollar difference alongside the worst loss. A rule can protect a little during a sell-off and still leave less money at the end.",
            "**Explore the chart.** A shorter view preserves earlier trades and peaks. Open Backtest to invest from a new starting date. Learn & glossary explains Bogle’s principles and where the two rules depart from them.",
        ],
    ),
    "Portfolio": (
        "How to try a deposit",
        [
            "**Enter current values.** Use the market value of each holding in USD. Share counts and original purchase prices would give the wrong weights. Start with the example if you prefer.",
            "**Choose the target and how to get there.** Fixed mix always aims for 56/24/20. Stress only can raise bonds. Stress + tech can also shift US stocks abroad. The last two use the latest scheduled review.",
            "**Try both trade policies.** Check the Sales and Remaining drift figures. Contributions only can leave gaps. Full rebalance can sell holdings to close those gaps.",
        ],
    ),
    "Signals": (
        "How to read the signals",
        [
            "**Read the latest close.** Each card counts how many of the last seven sessions met its daily test. Confirmation needs at least five hits including the latest close.",
            "**Trace the test.** Check both stress charts together. For tech, compare the three ranks with P90. A percentile is a historical ranking, never a forecast probability.",
            "**Check the review date.** A new reading can arrive between reviews. Scroll to the last decision to see which information actually informed its targets. The economic indicators are background only.",
        ],
    ),
    "Backtest": (
        "How to run a fair comparison",
        [
            "**Pick a period.** Try 1Y with the defaults. Date edits restart the investment but keep earlier signal history. Dragging on the plot only zooms in.",
            "**Change one thing.** Compare Stress only against Fixed mix for the bond rule. Compare Stress + tech against Stress only for the regional rule. The three share deposits, costs per trade and a selling policy.",
            "**Read return and risk together.** Check TWR, then Max drawdown and Costs. If paths overlap, switch to Gap vs fixed. Use Decision audit to see which targets actually changed.",
        ],
    ),
}


def reference(prefix):
    left, right = st.columns([1.55, 1])
    query = left.text_input(
        "Search terms",
        placeholder="Try TWR, P90, VTI or rentabilidad",
        key=f"{prefix}_search",
    )
    group = right.selectbox("Topic", ["All topics", *TERMS], key=f"{prefix}_topic")
    entries = lookup(query, None if group == "All topics" else group)
    if not entries:
        st.info("No matches. Try a shorter word or choose All topics.")
        return
    st.caption(
        f"{len(entries)} {'match' if len(entries) == 1 else 'matches'} · Search by name, ticker or keyword. Common Spanish search terms work too."
    )
    # All displayed text is from the curated dictionary, never from the search box.
    cards = "".join(
        f'<article><div class="eyebrow">{topic}</div><h3>{name}</h3><div class="copy">{meaning}</div></article>'
        for name, meaning, topic in entries
    )
    st.html(f'<div class="definitions">{cards}</div>')


@st.dialog("Glossary", width="large")
def glossary_dialog():
    st.caption("Close this window to return to your current settings.")
    reference("quick")


def guide(page):
    heading, steps = GUIDES[page]
    left, right = st.columns([4, 1], gap="small")
    with left.expander(heading):
        for i, step in enumerate(steps, start=1):
            st.markdown(f"{i}. {step}")
    if right.button(
        "Glossary",
        icon=":material/menu_book:",
        key="open_dictionary",
        use_container_width=True,
    ):
        glossary_dialog()


def note(heading, text):
    """Render a short interpretation from controlled labels and formatted numbers."""
    st.html(f'<div class="insight"><b>{heading}</b> {text}</div>')
