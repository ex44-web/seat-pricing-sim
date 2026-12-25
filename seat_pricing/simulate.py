"""Monte Carlo comparison of pricing policies with common random numbers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .demand import Market
from .dp import best_fixed_price, solve_dp
from .policies import Policy, default_policies


@dataclass
class FlightResult:
    revenue: float
    seats_sold: int
    buyer_surplus: float      # sum of (WTP - price) over buyers
    prices: list[float | None]  # price posted each day (None once sold out)
    seats_left: list[int]     # seats left at the end of each day


def run_flight(market: Market, policy: Policy, shoppers: list[np.ndarray],
               rng: np.random.Generator) -> FlightResult:
    """Sell one flight with ``policy`` against a fixed draw of ``shoppers``.

    Shoppers arrive in order within a day; each buys if price <= WTP and a seat is left.
    """
    policy.reset(rng)
    seats, revenue, surplus = market.capacity, 0.0, 0.0
    prices, left = [], []
    for t, wtp in enumerate(shoppers):
        if seats == 0:
            prices.append(None)
            left.append(0)
            continue
        p = policy.price(seats, t)
        buyers = wtp[wtp >= p][:seats]
        sold = len(buyers)
        seats -= sold
        revenue += p * sold
        surplus += float((buyers - p).sum())
        policy.update(p, sold)
        prices.append(p)
        left.append(seats)
    return FlightResult(revenue, market.capacity - seats, surplus, prices, left)


def compare(market: Market, policies: list[Policy], runs: int = 200, seed: int = 42) -> pd.DataFrame:
    """Run every policy on the same ``runs`` random flights.

    Returns one row per (run, policy) with revenue, seats sold and buyer surplus.
    """
    rows = []
    for k in range(runs):
        shoppers = market.sample_shoppers(np.random.default_rng([seed, k]))
        for policy in policies:
            # each policy gets the same private stream for its own randomness
            res = run_flight(market, policy, shoppers, np.random.default_rng([seed, k, 1]))
            rows.append({"run": k, "policy": policy.name, "revenue": res.revenue,
                         "seats_sold": res.seats_sold, "buyer_surplus": res.buyer_surplus})
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame, market: Market, benchmark: str = "Optimal (DP)") -> pd.DataFrame:
    """Mean revenue, spread, load factor and share of the benchmark's revenue per policy."""
    g = results.groupby("policy", sort=False)
    out = pd.DataFrame({
        "mean_revenue": g["revenue"].mean(),
        "sd_revenue": g["revenue"].std(),
        "load_factor": g["seats_sold"].mean() / market.capacity,
        "surplus_per_ticket": g["buyer_surplus"].sum() / g["seats_sold"].sum().clip(lower=1),
    })
    if benchmark in out.index:
        out["share_of_optimal"] = out["mean_revenue"] / out.loc[benchmark, "mean_revenue"]
    return out


def run_experiment(market: Market | None = None, runs: int = 200, seed: int = 42):
    """Convenience wrapper: solve the DP, find the best fixed price, compare all six policies.

    Returns ``(summary, results, dp_solution, fixed_price)``.
    """
    market = market or Market()
    dp = solve_dp(market)
    fixed_price, _ = best_fixed_price(market)
    results = compare(market, default_policies(market, dp, fixed_price), runs=runs, seed=seed)
    return summarize(results, market), results, dp, fixed_price
