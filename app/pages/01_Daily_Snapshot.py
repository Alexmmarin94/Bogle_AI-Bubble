import numpy as np
import pandas as pd
import streamlit as st
from lab.backtest import execute
from lab.guide import guide, note
from lab.market import ASSETS
from lab.policy import COMBINED, FIXED, STRESS
from lab.ui import cash, default, mix, section, stats, title

title(
    "Portfolio",
    "Plan a contribution",
    "Enter current market values in US dollars. Compare where new cash goes with and without sales. This calculator does not place orders.",
)
guide("Portfolio")
_, ledgers = default()
with st.container(border=True):
    section(
        "Current holdings",
        "VTI holds US stocks, VXUS holds stocks outside the US and BND holds US bonds. Replace the sample amounts or try changing only the deposit.",
    )
    cols = st.columns(4)
    held = np.array(
        [
            col.number_input(
                f"{name} · USD",
                0.0,
                1e10,
                v,
                step=100.0,
                help=f"Current value of all your {name} shares in US dollars. Use zero if you hold none.",
            )
            for col, name, v in zip(cols, ASSETS, [6100.0, 2100.0, 1800.0])
        ]
    )
    deposit = cols[3].number_input(
        "New cash · USD",
        0.0,
        1e10,
        250.0,
        step=50.0,
        help="Additional cash to invest, including any trading costs. Leave existing holdings in the other three boxes.",
    )
    a, b, c = st.columns([1.2, 1.3, 1])
    choice = a.selectbox(
        "Allocation rule",
        [FIXED, STRESS, COMBINED],
        help="Fixed mix targets 56/24/20. Stress only can raise bonds. Stress + tech also allows a shift from US to international stocks.",
    )
    method = b.selectbox(
        "Trade policy",
        ["Contributions only", "Full rebalance"],
        help="Choose whether to use new money alone or allow sales to reach the target weights.",
    )
    bp = c.number_input(
        "Cost per side · bp",
        0.0,
        100.0,
        5.0,
        step=1.0,
        help="A basis point is 0.01%. At 5 bp each USD 1,000 bought or sold costs USD 0.50.",
    )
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
largest = int(np.argmax(abs(weights - target)))
if sales and sold > 0.005:
    note(
        "Full rebalance.",
        f"The model sells {cash(sold, 2)} of existing holdings so it can reach the targets with this deposit. The table shows which funds it sells. Taxes on those sales are excluded.",
    )
elif np.max(abs(weights - target)) > 0.00005:
    note(
        "Why a gap remains.",
        f"{ASSETS[largest]} ends at {weights[largest]:.2%} against a {target[largest]:.2%} target. This deposit alone cannot close every gap. Try Full rebalance or see the minimum deposit below.",
    )
else:
    note(
        "At target.",
        "The resulting weights match the targets to within 0.01 percentage points. The figures above include trading costs.",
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
st.caption(
    "Target is the intended share after the deposit. Weight is the share actually reached. Gap is Weight minus Target in percentage points. A positive gap means the fund is overweight."
)
st.download_button(
    "Download trades", df.to_csv(index=False), "illustrative-trades.csv", "text/csv"
)
txt = (
    "The fixed mix keeps the same target weights at every review."
    if choice == FIXED
    else f"Research target for {last.name:%d %b %Y}, based on {last.observed:%d %b %Y}. Today's signals may differ."
)
st.html(f"""<div class="pair"><div class="panel hero"><div class="label">{choice} · target</div>{mix(target)}<div class="copy">{txt}</div></div>
<div class="panel"><div class="label">Minimum deposit to reach target without selling</div><div class="impact">{cash(needed, 2)}</div>
<div class="copy">At unchanged prices, the most overweight holding sets the minimum portfolio size. The estimate includes purchase costs.</div>
<div class="readout"><span class="note">Additional cash beyond your deposit</span><b>{cash(max(0, needed - deposit), 2)}</b></div></div></div>""")
if needed > 0.005:
    limiting = int(np.argmax(held / target))
    with st.expander("How is the minimum deposit calculated?"):
        st.write(
            f"Without sales, {ASSETS[limiting]} must keep at least USD {held[limiting]:,.2f}. To make that {target[limiting]:.1%} of the portfolio, divide its value by {target[limiting]:.3f}. That gives USD {held[limiting] / target[limiting]:,.2f} as the minimum total value after costs."
        )
        st.write(
            f"Subtract the current USD {held.sum():,.2f} and add the cost of buying the missing holdings at {bp:g} bp. The required deposit is USD {needed:,.2f}, including fees. This calculation assumes unchanged prices."
        )
st.caption(
    "Contribution-only mode distributes cash in proportion to positive dollar shortfalls. Existing holdings can stay outside the target bands. Cash values are processed in the app session and are not written to the repository."
)
