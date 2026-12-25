"""Compare the six pricing policies and save the headline charts to figures/.

Run from the repo root:  python examples/compare_policies.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from seat_pricing import Market, default_policies, run_experiment, run_flight

OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#191919"]  # DP drawn in ink
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})

market = Market()  # defaults: 100 seats, 60 days, 2.5 shoppers per seat
summary, results, dp, fixed_price = run_experiment(market, runs=500, seed=42)
print(f"Best fixed price ${fixed_price:.0f}; DP expected revenue ${dp.expected_revenue:,.0f}\n")
print(summary.round(3).to_string())

# 1. Share of optimal revenue ------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 3.8))
order = summary.sort_values("share_of_optimal")
colors = [INK if name == "Optimal (DP)" else SERIES[0] for name in order.index]
bars = ax.barh(order.index, order["share_of_optimal"] * 100, color=colors, height=0.55)
for bar, (name, row) in zip(bars, order.iterrows()):
    ax.text(bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2,
            f"{row.share_of_optimal:.0%}  (${row.mean_revenue:,.0f})", va="center", color=INK, fontsize=10)
lo = np.floor(order["share_of_optimal"].min() * 10) * 10 - 5
ax.set_xlim(lo, 106)
ax.set_xlabel("Share of optimal revenue (%)")
ax.grid(axis="x", color=GRID)
ax.set_axisbelow(True)
ax.set_title("Revenue per flight as a share of the optimal policy", loc="left", color=INK, fontweight="bold")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.text(0.01, 0.015, f"{len(results) // len(summary)} simulated flights, same shoppers for every policy. "
         f"Axis starts at {lo:.0f}%.", color=MUTED, fontsize=9)
fig.savefig(OUT / "share_of_optimal.png")

# 2. Optimal price by day and seats left ----------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.2))
cmap = LinearSegmentedColormap.from_list("blue", ["#e8f1fc", "#257de0", "#0b2f5c"])
table = dp.policy[:, 1:].T  # rows = seats left 1..C, columns = day
vmax = np.percentile(table, 90)
im = ax.imshow(table, origin="lower", aspect="auto", cmap=cmap, vmax=vmax,
               extent=[0, market.horizon, 0.5, market.capacity + 0.5])
cb = fig.colorbar(im, ax=ax, pad=0.02)
cb.set_label(rf"Optimal price (\$; top 10% shown as \${vmax:.0f}+)")
cb.outline.set_visible(False)
ax.set_xlabel("Day of booking window (departure at right)")
ax.set_ylabel("Seats left")
ax.set_title("The optimal price rises as seats run out and departure nears", loc="left", color=INK, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "dp_price_heatmap.png")

# 3. One flight replayed ------------------------------------------------------
policies = default_policies(market, dp, fixed_price)
shoppers = market.sample_shoppers(np.random.default_rng([42, 0]))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
for color, policy in zip(SERIES, policies):
    res = run_flight(market, policy, shoppers, np.random.default_rng([42, 0, 1]))
    days = np.arange(market.horizon + 1)
    prices = [np.nan if p is None else p for p in res.prices]
    a1.step(days, prices + [prices[-1]], where="post", color=color, lw=2, label=policy.name)
    a2.plot(days, [market.capacity] + res.seats_left, color=color, lw=2, label=policy.name)
a1.set_title("Price posted each day", loc="left", color=INK, fontweight="bold")
a2.set_title("Seats left", loc="left", color=INK, fontweight="bold")
for a in (a1, a2):
    a.set_xlabel("Day")
    a.grid(color=GRID)
    a.set_axisbelow(True)
a1.set_ylabel("Price ($)")
a2.legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "replay_one_flight.png")

print(f"\nSaved charts to {OUT}")
