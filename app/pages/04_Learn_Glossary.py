import streamlit as st
from lab.market import ROOT
from lab.ui import snapshot, stats, title

market = snapshot()
title(
    "Research protocol",
    "From a close to a portfolio",
    "Version 2 uses one decision engine for historical and current targets. Every rule is an explicit research assumption. None was validated on an untouched future period.",
)
stats(
    [
        ("Common history", f"{len(market.prices):,}", "Positive-volume sessions"),
        ("Zero-volume rows", str(market.excluded), "Excluded across funds"),
        ("Quality flags", str(len(market.alerts)), "Current input files"),
    ]
)
st.markdown(
    (ROOT / "content/learn/daily_state_tilts_and_indicators.md").read_text(
        encoding="utf-8"
    )
)
with st.expander("Further reading on passive investing"):
    st.markdown((ROOT / "content/learn/boglehead.md").read_text(encoding="utf-8"))
