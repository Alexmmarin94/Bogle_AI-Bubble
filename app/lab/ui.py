"""Shared visual vocabulary and content-keyed Streamlit caches."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .backtest import NO_SALES, REBALANCE, SPLIT, Plan, compare, summarize
from .market import ASSETS, START, fingerprint, load_market
from .policy import BASE, COMBINED, DEFAULT_POLICY, FIXED, STRESS, WORLD, features

COLORS = {
    FIXED: "#103c4c",
    STRESS: "#ad6809",
    COMBINED: "#008575",
    WORLD: "#7251ac",
    SPLIT: "#307db5",
    NO_SALES: "#ba475a",
    REBALANCE: "#ba475a",
}
FUND_COLORS = ("#69dfbb", "#83b6f2", "#ffcd79")
NAMES = ("US stocks", "Ex-US", "US bonds")
PLAN = Plan()


@st.cache_data(show_spinner=False, max_entries=3)
def _load(stamp):
    return load_market()


def snapshot():
    try:
        return _load(fingerprint())
    except (OSError, ValueError, KeyError) as err:
        st.error(
            f"Market data unavailable. No portfolio estimates were calculated. {err}"
        )
        st.stop()


@st.cache_data(show_spinner=False, max_entries=12)
def result(stamp, plan=PLAN, policy=DEFAULT_POLICY, start=START, end=None):
    return compare(_load(stamp).prices, plan, policy, start, end)


def default():
    return result(fingerprint())


def brand(market):
    st.html(Path(__file__).with_name("styles.css"))
    dt = market.prices.index[-1]
    stale = (pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - dt).days > 7
    state = "Last valid close" if not stale else "Stale prices"
    color = "#087969" if not stale and not market.alerts else "#bf692a"
    st.html(
        f'<div class="brand"><div class="logo"><i></i>Bogle &amp; AI Bubble</div><div class="stamp"><span class="pip" style="background:{color}"></span>{state} &nbsp; {dt:%d %b %Y} &nbsp; / &nbsp; USD</div></div>'
    )
    if stale:
        st.warning(
            "The last clean close is more than seven days old. Refresh the input data before using this snapshot."
        )


def title(kicker, headline, text):
    st.html(
        f'<div class="lede"><div class="eyebrow">{kicker}</div><div role="heading" aria-level="1" class="title">{headline}</div><div class="deck">{text}</div></div>'
    )


def section(headline, text=""):
    st.html(
        f'<div role="heading" aria-level="2" class="section">{headline}</div><div class="deck">{text}</div>'
    )


def stats(items):
    body = "".join(
        f'<div class="stat"><div class="label">{label}</div><div class="num">{value}</div><div class="note">{detail}</div></div>'
        for label, value, detail in items
    )
    st.html(f'<div class="metrics" style="--n:{len(items)}">{body}</div>')


def cash(value, decimals=0):
    return f"{'−' if value < 0 else ''}${abs(value):,.{decimals}f}"


def pp(value):
    return f"{100 * value:+.2f} pp" if np.isfinite(value) else "—"


def mix(weights=BASE):
    us, international, bonds = weights
    stops = f"{FUND_COLORS[0]} 0 {us:.4%},{FUND_COLORS[1]} {us:.4%} {us + international:.4%},{FUND_COLORS[2]} {us + international:.4%} 100%"
    lines = "".join(
        f'<div class="lineitem"><span><span class="pip" style="background:{c}"></span>{k}<small>{name}</small></span><b>{v:.1%}</b></div>'
        for k, name, v, c in zip(ASSETS, NAMES, weights, FUND_COLORS)
    )
    return f'<div class="summary"><div class="ring" style="background:conic-gradient({stops})"><div><strong>{1 - bonds:.0%}</strong><span class="note">Equity</span></div></div><div class="positions">{lines}</div></div>'


def chart(
    series,
    fmt=".1%",
    colors=None,
    height=345,
    shaded=False,
    ylabel="",
    threshold=None,
    interactive=False,
    xlabel="",
):
    colors = colors or COLORS
    fig = go.Figure()
    x_index = next(iter(series.values())).index
    for name, y in series.items():
        color = colors.get(name, "#008575")
        fig.add_scatter(
            x=y.index,
            y=y,
            name=name,
            mode="lines",
            line={
                "width": 2.1,
                "color": color,
                "dash": {
                    STRESS: "dot",
                    SPLIT: "longdash",
                    NO_SALES: "dashdot",
                    REBALANCE: "dashdot",
                    COMBINED: "dash",
                }.get(name, "solid")
                if interactive
                else "solid",
            },
            fill="tozeroy" if shaded else None,
            fillcolor="rgba(0,133,117,0.09)",
            hovertemplate=name + "  %{y:" + fmt + "}<extra></extra>",
        )
    if threshold is not None:
        fig.add_hline(
            y=threshold, line_dash="dot", line_color="#af640d", line_width=1.5
        )
    fig.update_layout(
        height=height,
        margin={"l": 62 if "$" in fmt else 46, "r": 20, "t": 18, "b": 32},
        hovermode="x unified",
        font={"family": "Arial, sans-serif", "color": "#506770", "size": 12},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "y": 1.04, "x": 0, "yanchor": "bottom"},
        showlegend=len(series) > 1,
        dragmode="zoom" if interactive else False,
        xaxis={
            "automargin": True,
            "showgrid": False,
            "showline": False,
            "nticks": 7,
            "fixedrange": not interactive,
            "title": xlabel or None,
            "hoverformat": "%d %b %Y"
            if isinstance(x_index, pd.DatetimeIndex)
            else None,
            "dtick": 1
            if isinstance(x_index, pd.RangeIndex) and len(x_index) <= 7
            else None,
        },
        yaxis={
            "automargin": True,
            "tickformat": fmt,
            "nticks": 6,
            "gridcolor": "#e1e9e7",
            "zeroline": False,
            "title": ylabel,
            "fixedrange": not interactive,
        },
    )
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": "hover" if interactive else False,
            "displaylogo": False,
            "scrollZoom": False,
            "modeBarButtonsToRemove": ["select2d", "lasso2d"],
            "doubleClick": "reset",
        },
        theme=None,
    )


def table(runs, reference=None):
    df = pd.DataFrame({k: summarize(v) for k, v in runs.items()}).T
    if reference is not None:
        df.insert(1, "vs fixed", df["Ending wealth"] - reference.wealth.iloc[-1])
    for col in df:
        if col in ("Ending wealth", "Costs", "vs fixed"):
            df[col] = df[col].map(lambda v: f"${v:,.2f}")
        elif col not in ("Trough", "Recovered"):
            df[col] = df[col].map(lambda v: f"{v:.2%}" if np.isfinite(v) else "—")
    st.dataframe(df, use_container_width=True)


def signal_card(label, signal, row, desc):
    days = int(row[signal + "_days"])
    state = "Confirmed" if row[signal + "_on"] else "Inactive"
    return f"""<div class="panel"><div class="topline"><span class="label">{label}</span><span class="tag">{state}</span></div>
        <div class="maintext">{days} of 7 sessions</div><div class="copy">{desc}</div></div>"""


def status():
    row = features(snapshot().prices).iloc[-1]
    a = signal_card(
        "Market stress",
        "stress",
        row,
        f"SPY is {row.drawdown:.1%} from its one-year high. Realized volatility ranks at P{100 * row.vol_rank:.1f}.",
    )
    b = signal_card(
        "Tech leadership",
        "tech",
        row,
        f"Median relative performance ranks at P{row.tech_rank * 100:.1f}. The rule requires P90 or higher.",
    )
    st.html(f'<div class="pair">{a}{b}</div>')
