import numpy as np
import pandas as pd
import streamlit as st
from lab.backtest import execute
from lab.market import ASSETS
from lab.policy import COMBINED, FIXED, STRESS
from lab.ui import cash, default, mix, section, stats, title

title(
    "Portfolio",
    "Plan a contribution",
    "Enter current market values in US dollars. Compare where new cash goes with and without sales. This calculator does not place orders.",
)
_, ledgers = default()
with st.container(border=True):
    section(
        "Current holdings",
        "The example values are editable. Targets refer to the whole portfolio after the deposit.",
    )
    cols = st.columns(4)
    held = np.array(
        [
            col.number_input(f"{name} · USD", 0.0, 1e10, v, step=100.0)
            for col, name, v in zip(cols, ASSETS, [6100.0, 2100.0, 1800.0])
        ]
    )
    deposit = cols[3].number_input("New cash · USD", 0.0, 1e10, 250.0, step=50.0)
    a, b, c = st.columns([1.2, 1.3, 1])
    choice = a.selectbox("Allocation rule", [FIXED, STRESS, COMBINED])
    method = b.selectbox("Trade policy", ["Contributions only", "Full rebalance"])
    bp = c.number_input("Cost per side · bp", 0.0, 100.0, 5.0, step=1.0)
    sales = method == "Full rebalance"
if not held.sum() + deposit:
    st.info("Enter a holding or a cash contribution to calculate the allocation.")
    st.stop()
last = ledgers[choice].iloc[-1]
target = last[list(ASSETS)].to_numpy(float)
after, fee, sold = execute(held, target, deposit, bp / 10000, sales)
weights = after / after.sum()
needed = max(0.0, (held / target).max() - held.sum()) * (1 + bp / 10000)
stats(
    [
        ("Portfolio after costs", cash(after.sum()), "Including new cash"),
        ("Sales", cash(sold), "Before tax"),
        ("Trading cost", f"${fee:,.2f}", f"{bp:g} bp per dollar traded"),
        (
            "Remaining drift",
            f"{100 * max(abs(weights - target)):.2f} pp",
            "Largest absolute gap",
        ),
    ]
)
section(
    "Illustrative trades",
    "Positive amounts are purchases. Negative amounts are sales. Figures assume fractional shares and no taxes.",
)
df = pd.DataFrame(
    {
        "Fund": ASSETS,
        "Before ($)": held,
        "Target (%)": target * 100,
        "Trade ($)": after - held,
        "After ($)": after,
        "Weight (%)": weights * 100,
        "Gap (pp)": (weights - target) * 100,
    }
)
st.dataframe(df.round(3), use_container_width=True, hide_index=True)
st.download_button(
    "Download trades", df.to_csv(index=False), "illustrative-trades.csv", "text/csv"
)
txt = (
    "The fixed mix is the policy anchor."
    if choice == FIXED
    else f"Research target for {last.name:%d %b %Y}, based on {last.observed:%d %b %Y}. Today's signals may differ."
)
st.html(f"""<div class="pair"><div class="panel hero"><div class="label">{choice} · target</div>{mix(target)}<div class="copy">{txt}</div></div>
<div class="panel"><div class="label">Minimum deposit to reach target without selling</div><div class="impact">{cash(needed)}</div>
<div class="copy">At unchanged prices, the most overweight holding sets the minimum portfolio size. The estimate includes purchase costs.</div>
<div class="readout"><span class="note">Additional cash beyond your deposit</span><b>{cash(max(0, needed - deposit))}</b></div></div></div>""")
st.caption(
    "Contribution-only mode distributes cash in proportion to positive dollar shortfalls. Existing holdings can stay outside the target bands. Cash values are processed in the app session and are not written to the repository."
)
