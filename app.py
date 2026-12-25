"""Streamlit app for the airline seat pricing simulator.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from seat_pricing import Market, best_fixed_price, compare, default_policies, run_flight, solve_dp, summarize

st.set_page_config(page_title="Airline seat pricing simulator", page_icon="✈️", layout="wide")

POLICY_ORDER = ["Best fixed price", "Fare classes", "Calendar schedule",
                "Re-solving (fluid)", "Learning (Thompson)", "Optimal (DP)"]
COLORS = ["#8a94a3", "#257de0", "#00b894", "#f47230", "#ee7fac", "#191919"]
COLOR_SCALE = alt.Scale(domain=POLICY_ORDER, range=COLORS)

PRESETS = {
    "Default": dict(capacity=100, horizon=60, shoppers_per_seat=2.5, business_share_end=0.7,
                    wtp_leisure=100, wtp_business=500),
    "Holiday rush": dict(capacity=100, horizon=45, shoppers_per_seat=5.5, business_share_end=0.3,
                         wtp_leisure=150, wtp_business=400),
    "Business route": dict(capacity=80, horizon=30, shoppers_per_seat=3.0, business_share_end=0.85,
                           wtp_leisure=140, wtp_business=560),
    "Off-peak leisure": dict(capacity=150, horizon=75, shoppers_per_seat=1.75, business_share_end=0.15,
                             wtp_leisure=110, wtp_business=300),
}
SENSITIVITY_LEVELS = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]


# ---------------------------------------------------------------- cached model work
@st.cache_resource(show_spinner=False)
def prepare(params: tuple) -> tuple:
    """Solve the DP and find the best fixed price for one market (cached per settings)."""
    market = Market(**dict(params))
    dp = solve_dp(market)
    price, expected = best_fixed_price(market)
    return market, dp, price, expected


@st.cache_data(show_spinner=False)
def experiment(params: tuple, runs: int, seed: int) -> pd.DataFrame:
    market, dp, price, _ = prepare(params)
    return compare(market, default_policies(market, dp, price), runs=runs, seed=seed)


@st.cache_data(show_spinner=False)
def replay(params: tuple, run: int, seed: int) -> pd.DataFrame:
    market, dp, price, _ = prepare(params)
    shoppers = market.sample_shoppers(np.random.default_rng([seed, run]))
    rows = []
    for policy in default_policies(market, dp, price):
        res = run_flight(market, policy, shoppers, np.random.default_rng([seed, run, 1]))
        for t, (p, left) in enumerate(zip(res.prices, res.seats_left)):
            rows.append({"policy": policy.name, "day": t + 1, "price": p, "seats_left": left,
                         "flight_revenue": res.revenue})
        rows.append({"policy": policy.name, "day": 0, "price": None, "seats_left": market.capacity,
                     "flight_revenue": res.revenue})
    return pd.DataFrame(rows).sort_values(["policy", "day"])


@st.cache_data(show_spinner=False)
def sensitivity_point(params: tuple, spp: float, seed: int, runs: int = 60) -> dict:
    p = dict(params)
    p["shoppers_per_seat"] = spp
    key = tuple(sorted(p.items()))
    s = summarize(experiment(key, runs, seed), prepare(key)[0])
    return s["share_of_optimal"].to_dict()


# ---------------------------------------------------------------- sidebar controls
with st.sidebar:
    st.header("Flight and demand")
    preset = st.selectbox("Preset", list(PRESETS), key="preset")
    d = PRESETS[preset]
    capacity = st.slider("Seats", 40, 200, d["capacity"], 10, key=f"cap_{preset}")
    horizon = st.slider("Booking window (days)", 14, 90, d["horizon"], key=f"win_{preset}")
    spp = st.slider("Shoppers per seat", 1.0, 6.0, float(d["shoppers_per_seat"]), 0.25, key=f"spp_{preset}",
                    help="Expected shoppers over the whole window, divided by seats.")
    biz = st.slider("Business share near departure", 0.0, 0.9, float(d["business_share_end"]), 0.05,
                    key=f"biz_{preset}", format="%.2f")
    wtp_l = st.slider("Leisure average willingness to pay ($)", 60, 250, d["wtp_leisure"], 10, key=f"mul_{preset}")
    wtp_b = st.slider("Business average willingness to pay ($)", 200, 700, d["wtp_business"], 10, key=f"mub_{preset}")
    st.header("Simulation")
    runs = st.number_input("Simulated flights", 20, 1000, 200, 20)
    seed = st.number_input("Random seed", 1, 99_999, 42)
    shown = st.multiselect("Policies to show", POLICY_ORDER, default=POLICY_ORDER)

params = tuple(sorted(dict(capacity=capacity, horizon=horizon, shoppers_per_seat=spp, business_share_end=biz,
                           wtp_leisure=float(wtp_l), wtp_business=float(wtp_b)).items()))

with st.spinner("Solving the dynamic program and simulating flights…"):
    market, dp, fixed_price, _ = prepare(params)
    results = experiment(params, int(runs), int(seed))
summary = summarize(results, market).reindex(POLICY_ORDER)
shown = shown or POLICY_ORDER

# ---------------------------------------------------------------- headline
dp_mean, fixed_mean = summary.loc["Optimal (DP)", "mean_revenue"], summary.loc["Best fixed price", "mean_revenue"]
practical = summary.drop(["Optimal (DP)", "Best fixed price"])["mean_revenue"].idxmax()
gain = summary.loc[practical, "mean_revenue"] / fixed_mean - 1
headline = (f"{practical} earns {gain:.0%} more than one fixed price" if gain > 0.01
            else "A single fixed price holds its own on this flight")

st.title(headline)
st.caption("One flight, a fixed number of seats, shoppers with different willingness to pay. "
           "Every policy faces exactly the same shoppers. Sample model with made-up parameters.")

c1, c2, c3 = st.columns(3)
c1.metric("Optimal vs. best fixed price", f"{dp_mean / fixed_mean - 1:+.1%}",
          f"${dp_mean - fixed_mean:,.0f} more per flight")
c2.metric("Optimal revenue per flight", f"${dp_mean:,.0f}",
          f"{summary.loc['Optimal (DP)', 'load_factor']:.0%} of seats sold", delta_color="off", delta_arrow="off")
c3.metric("Best fixed price", f"${fixed_price:,.0f}",
          f"earns ${fixed_mean:,.0f}, {summary.loc['Best fixed price', 'load_factor']:.0%} full", delta_color="off", delta_arrow="off")

tab_compare, tab_replay, tab_dp, tab_sens, tab_how = st.tabs(
    ["Compare policies", "Replay one flight", "Optimal prices", "Sensitivity", "How it works"])

# ---------------------------------------------------------------- compare
with tab_compare:
    table = summary.loc[shown].reset_index().rename(columns={"index": "policy"})
    bars = alt.Chart(table).mark_bar(cornerRadiusEnd=4, height=22).encode(
        x=alt.X("mean_revenue:Q", title="Mean revenue per flight ($)", axis=alt.Axis(format="$,.0f")),
        y=alt.Y("policy:N", sort=shown, title=None),
        color=alt.Color("policy:N", scale=COLOR_SCALE, legend=None),
        tooltip=[alt.Tooltip("policy:N", title="Policy"),
                 alt.Tooltip("mean_revenue:Q", title="Mean revenue", format="$,.0f"),
                 alt.Tooltip("share_of_optimal:Q", title="Share of optimal", format=".1%"),
                 alt.Tooltip("load_factor:Q", title="Seats sold", format=".0%"),
                 alt.Tooltip("sd_revenue:Q", title="Std. dev.", format="$,.0f")],
    )
    labels = bars.mark_text(align="left", dx=6, color="gray").encode(
        text=alt.Text("share_of_optimal:Q", format=".0%"), color=alt.value("gray"))
    st.altair_chart((bars + labels).properties(height=46 * len(shown)), width="stretch")
    st.caption("Labels show each policy's share of the optimal (DP) mean revenue.")

    fare = default_policies(market, dp, fixed_price)[1]
    st.markdown(f"**Fare classes:** {' / '.join(f'${f:,.0f}' for f in fare.fares)}, with "
                f"{fare.protect_top} seats protected for the top fare and {fare.protect_top_two} for the top two.")

    st.dataframe(
        table[["policy", "mean_revenue", "share_of_optimal", "load_factor", "sd_revenue", "surplus_per_ticket"]],
        hide_index=True, width="stretch",
        column_config={
            "policy": "Policy",
            "mean_revenue": st.column_config.NumberColumn("Mean revenue", format="$%.0f"),
            "share_of_optimal": st.column_config.ProgressColumn("Share of optimal", format="percent",
                                                                min_value=0.0, max_value=1.0),
            "load_factor": st.column_config.NumberColumn("Seats sold", format="percent"),
            "sd_revenue": st.column_config.NumberColumn("Std. dev.", format="$%.0f"),
            "surplus_per_ticket": st.column_config.NumberColumn(
                "Buyer surplus / ticket", format="$%.0f",
                help="Average amount buyers would have paid above the ticket price."),
        })
    st.download_button("Download per-flight results (CSV)", results.to_csv(index=False),
                       file_name="seat_pricing_results.csv", mime="text/csv")

# ---------------------------------------------------------------- replay
with tab_replay:
    st.write("Every policy faces the same shoppers on the same days. Pick a flight to see how each one "
             "moves its price and how fast it sells the plane.")
    run = st.slider("Flight number", 1, int(runs), 1) - 1
    rp = replay(params, run, int(seed))
    rp = rp[rp.policy.isin(shown)]
    rev = rp.groupby("policy")["flight_revenue"].first()
    st.caption(" · ".join(f"{p}: ${rev[p]:,.0f}" for p in shown if p in rev.index))

    color = alt.Color("policy:N", scale=COLOR_SCALE, sort=POLICY_ORDER, title=None,
                      legend=alt.Legend(orient="bottom", columns=2, labelLimit=220, values=shown))
    tip = [alt.Tooltip("policy:N", title="Policy"), alt.Tooltip("day:Q", title="Day")]
    price_chart = alt.Chart(rp.dropna(subset=["price"])).mark_line(interpolate="step-after", strokeWidth=2).encode(
        x=alt.X("day:Q", title="Day of booking window"),
        y=alt.Y("price:Q", title="Price ($)", axis=alt.Axis(format="$,.0f")),
        color=color, tooltip=tip + [alt.Tooltip("price:Q", title="Price", format="$,.0f")],
    ).properties(title="Price posted each day", height=320)
    left_chart = alt.Chart(rp).mark_line(strokeWidth=2).encode(
        x=alt.X("day:Q", title="Day of booking window"),
        y=alt.Y("seats_left:Q", title="Seats left"),
        color=color, tooltip=tip + [alt.Tooltip("seats_left:Q", title="Seats left")],
    ).properties(title="Seats left", height=320)
    a, b = st.columns(2)
    a.altair_chart(price_chart, width="stretch")
    b.altair_chart(left_chart, width="stretch")

# ---------------------------------------------------------------- DP heatmap
with tab_dp:
    st.write("Dynamic programming finds the revenue-maximizing price in every state: how many seats are left "
             "and how many days remain. Hover over the map to read a price.")
    grid = pd.DataFrame(
        [(t + 1, s, dp.policy[t, s]) for t in range(market.horizon) for s in range(1, market.capacity + 1)],
        columns=["day", "seats_left", "price"])
    cap = float(np.percentile(grid["price"], 90))
    heat = alt.Chart(grid).mark_rect().encode(
        x=alt.X("day:O", title="Day of booking window (departure at right)",
                axis=alt.Axis(values=list(range(0, market.horizon + 1, 10)), labelAngle=0)),
        y=alt.Y("seats_left:O", title="Seats left", sort="descending",
                axis=alt.Axis(values=list(range(0, market.capacity + 1, 20)))),
        color=alt.Color("price:Q", title="Optimal price ($)",
                        scale=alt.Scale(scheme="blues", domainMax=cap, clamp=True)),
        tooltip=[alt.Tooltip("day:O", title="Day"), alt.Tooltip("seats_left:O", title="Seats left"),
                 alt.Tooltip("price:Q", title="Optimal price", format="$,.0f")],
    ).properties(height=420)
    st.altair_chart(heat, width="stretch")
    st.caption(f"Colors top out at ${cap:,.0f} (90th percentile); a few states near sell-out are priced higher.")

# ---------------------------------------------------------------- sensitivity
with tab_sens:
    st.write("How close does each policy get to optimal as demand goes from thin to heavy? "
             "Everything else stays as set in the sidebar; each point uses 60 simulated flights.")
    if st.button("Run sensitivity analysis", type="primary"):
        bar = st.progress(0.0, text="Solving each demand level…")
        rows = []
        for i, level in enumerate(SENSITIVITY_LEVELS):
            for policy, share in sensitivity_point(params, level, int(seed)).items():
                rows.append({"shoppers_per_seat": level, "policy": policy, "share": share})
            bar.progress((i + 1) / len(SENSITIVITY_LEVELS), text=f"Demand level {i + 1} of {len(SENSITIVITY_LEVELS)}")
        bar.empty()
        st.session_state["sens"] = (params, int(seed), pd.DataFrame(rows))
    saved = st.session_state.get("sens")
    if saved and saved[0] == params and saved[1] == int(seed):
        sens = saved[2]
        sens = sens[sens.policy.isin(shown) & (sens.policy != "Optimal (DP)")]
        line = alt.Chart(sens).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2).encode(
            x=alt.X("shoppers_per_seat:Q", title="Shoppers per seat"),
            y=alt.Y("share:Q", title="Share of optimal revenue", axis=alt.Axis(format="%"),
                    scale=alt.Scale(zero=False)),
            color=alt.Color("policy:N", scale=COLOR_SCALE, sort=POLICY_ORDER, title=None,
                            legend=alt.Legend(orient="bottom", columns=3, labelLimit=220,
                                              values=[p for p in shown if p != "Optimal (DP)"])),
            tooltip=[alt.Tooltip("policy:N", title="Policy"),
                     alt.Tooltip("shoppers_per_seat:Q", title="Shoppers per seat"),
                     alt.Tooltip("share:Q", title="Share of optimal", format=".1%")],
        ).properties(height=360)
        st.altair_chart(line, width="stretch")
        fixed = sens[sens.policy == "Best fixed price"].set_index("shoppers_per_seat")["share"]
        if len(fixed):
            worst = fixed.idxmin()
            st.markdown(f"A fixed price falls furthest behind at **{worst:g} shoppers per seat** "
                        f"({1 - fixed[worst]:.0%} below optimal).")
    elif saved:
        st.info("Settings changed since the last run. Run the analysis again to update it.")

# ---------------------------------------------------------------- how it works
with tab_how:
    st.markdown("""
**Shoppers.** Each day brings a Poisson number of shoppers, rising toward departure. Each is leisure or
business; the business share grows from 5% to the level you set, mostly in the final weeks.

**Willingness to pay.** Exponential, with separate averages for leisure and business. A shopper buys if the
day's price is at or below their willingness to pay and a seat is left. Because arrivals are Poisson and
willingness to pay is exponential, buyers at a fixed price are also Poisson, so expected revenue can be
computed exactly.

| Policy | Knows demand? | How it prices |
|---|---|---|
| Best fixed price | Yes | One price all window, chosen by exact search over a $10 grid |
| Fare classes | Yes | Three fares with nested booking limits from EMSR-b (Littlewood's rule generalized) |
| Calendar schedule | Partly | Steps up weekly from 70% to 210% of the fixed price, ignoring sales |
| Re-solving (fluid) | Yes | Each day, re-picks the price that maximizes revenue if demand arrived exactly at its expected level |
| Learning (Thompson) | No | Gamma posterior on daily sales at ten candidate prices; learns during the flight |
| Optimal (DP) | Yes | Backward induction over (day, seats left); no policy can beat it in expectation |

Code and tests: the `seat_pricing` package in this repository.
""")
