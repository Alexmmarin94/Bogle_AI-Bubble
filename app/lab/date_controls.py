"""Synchronized date inputs without the browser's clock-based range shortcuts."""

from datetime import timedelta

import streamlit as st

from .windows import PERIODS, preset_window, trading_window


def investment_window(index):
    state = st.session_state
    first, last = preset_window(index, "All")

    def assign(dates):
        state.bt_start, state.bt_end = dates
        state.bt_applied = dates

    def choose_period():
        state.pop("bt_note", None)
        if state.bt_period != "Custom":
            assign(preset_window(index, state.bt_period))

    def manual(source):
        state.bt_period = "Custom"
        request = (
            state.bt_span if source == "slider" else (state.bt_start, state.bt_end)
        )
        state.pop("bt_note", None)
        if None in request:
            return
        try:
            actual = trading_window(index, *request)
        except ValueError:
            return
        if actual != request:
            state.bt_note = f"Adjusted to available closes · {actual[0]:%d %b %Y} – {actual[1]:%d %b %Y}. A return needs two sessions."
        assign(actual)

    if "bt_start" not in state:
        state.bt_period = "All"
        assign((first, last))
    elif state.get("bt_bounds") != (first, last):
        if state.bt_period == "Custom":
            manual("calendar")
        else:
            choose_period()
    state.bt_bounds = (first, last)

    st.radio(
        "Investment period",
        PERIODS,
        horizontal=True,
        key="bt_period",
        on_change=choose_period,
    )
    a, b, c = st.columns([1, 1, 1.9])
    # Keep real endpoints inside the native calendar bounds. Python resolves them
    # to the trading index, including dates on a weekend or after the last feed.
    for col, name, key in [
        (a, "Start date", "bt_start"),
        (b, "End date · inclusive", "bt_end"),
    ]:
        col.date_input(
            name,
            value=None,
            min_value=first - timedelta(days=31),
            max_value=last + timedelta(days=366),
            format="DD/MM/YYYY",
            key=key,
            on_change=manual,
            args=("calendar",),
        )
    c.slider(
        "Drag to rerun a shorter period",
        min_value=first,
        max_value=last,
        value=state.bt_applied,
        format="DD MMM YYYY",
        key="bt_span",
        on_change=manual,
        args=("slider",),
    )
    if state.get("bt_note"):
        st.caption(state.bt_note)
    if state.bt_start is None or state.bt_end is None:
        st.info("Choose both dates, or use a quick period above.")
        st.stop()
    try:
        return trading_window(index, state.bt_start, state.bt_end)
    except ValueError as exc:
        st.info(str(exc) + " Choose All to reset.")
        st.stop()
