"""Streamlit entry point. Pages share a single market snapshot and policy."""

import streamlit as st
from lab.ui import brand, snapshot

st.set_page_config(
    page_title="Bogle & AI Bubble · Portfolio Lab",
    page_icon="◒",
    layout="wide",
    initial_sidebar_state="collapsed",
)

pages = [
    st.Page("pages/overview.py", title="Overview", default=True),
    st.Page("pages/01_Daily_Snapshot.py", title="Portfolio", url_path="Daily_Snapshot"),
    st.Page(
        "pages/02_AI_Bubble_Diagnostics.py",
        title="Signals",
        url_path="AI_Bubble_Diagnostics",
    ),
    st.Page(
        "pages/03_Portfolio_Actions_Backtest.py",
        title="Backtest",
        url_path="Portfolio_Actions_Backtest",
    ),
    st.Page(
        "pages/04_Learn_Glossary.py",
        title="Learn & glossary",
        url_path="Learn_Glossary",
    ),
]
page = st.navigation(pages, position="hidden")
market = snapshot()
brand(market)
with st.container(key="mainnav"):
    for tab, item in zip(st.columns(len(pages), gap="small"), pages):
        tab.page_link(item, label=item.title, use_container_width=True)
if market.alerts:
    st.warning(
        "Data quarantine in effect. Results stop at the last clean session. "
        + " · ".join(market.alerts)
    )
page.run()
st.divider()
st.caption(
    "Bogle & AI Bubble   /   Research edition 2.0    ·    Hypothetical USD results. No personal investment advice.    ·    [Source code](https://github.com/Alexmmarin94/Bogle_AI-Bubble)"
)
