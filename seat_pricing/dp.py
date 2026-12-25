"""Exact expected-revenue calculations: the optimal dynamic policy and the
best single fixed price.

State: (day t, seats left s). On day t the seller posts a price p from the
grid; buyers that day are Poisson(lambda_t * q_t(p)) and sales are capped at s.

    V_t(s) = max_p  E[ p * min(K, s) + V_{t+1}(s - min(K, s)) ],  K ~ Poisson(lambda_t q_t(p))
    V_T(s) = 0   (unsold seats are worth nothing after departure)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson

from .demand import Market


def _poisson_pmf(mean: float, capacity: int) -> np.ndarray:
    """Poisson pmf for k = 0..capacity, trimmed where the tail is negligible."""
    kmax = int(min(capacity, np.ceil(mean + 10 * np.sqrt(mean + 1) + 10)))
    return poisson.pmf(np.arange(kmax + 1), mean)


def _expected_values(price: float, pmf: np.ndarray, v_next: np.ndarray) -> np.ndarray:
    """E[revenue today + value tomorrow] for every seats-left level s = 0..C at one price.

    Sales are min(K, s): for k < s the seller sells k seats; any k >= s sells out.
    """
    C = len(v_next) - 1
    s = np.arange(C + 1)[:, None]            # (C+1, 1)
    k = np.arange(len(pmf))[None, :]          # (1, K)
    valid = k < s                              # demand below seats left
    idx = np.where(valid, s - k, 0)
    partial = np.where(valid, pmf * (price * k + v_next[idx]), 0.0).sum(axis=1)
    sellout_prob = np.clip(1.0 - np.where(valid, pmf, 0.0).sum(axis=1), 0.0, 1.0)
    out = partial + sellout_prob * (price * s[:, 0] + v_next[0])
    out[0] = 0.0
    return out


@dataclass
class DPSolution:
    value: np.ndarray   # value[t, s], shape (T + 1, C + 1)
    policy: np.ndarray  # optimal price policy[t, s], shape (T, C + 1); column 0 unused

    @property
    def expected_revenue(self) -> float:
        return float(self.value[0, -1])


def solve_dp(market: Market) -> DPSolution:
    """Backward induction over (day, seats left) on the market's price grid."""
    T, C, grid = market.horizon, market.capacity, market.price_grid
    value = np.zeros((T + 1, C + 1))
    policy = np.zeros((T, C + 1))
    for t in range(T - 1, -1, -1):
        means = market.expected_buyers(t, grid)
        candidates = np.array(
            [_expected_values(p, _poisson_pmf(m, C), value[t + 1]) for p, m in zip(grid, means)]
        )  # (n_prices, C + 1)
        best = candidates.argmax(axis=0)
        value[t] = candidates[best, np.arange(C + 1)]
        policy[t] = grid[best]
    return DPSolution(value=value, policy=policy)


def fixed_price_revenue(market: Market, price: float) -> float:
    """Exact expected revenue of charging ``price`` every day."""
    v = np.zeros(market.capacity + 1)
    for t in range(market.horizon - 1, -1, -1):
        v = _expected_values(price, _poisson_pmf(market.expected_buyers(t, price), market.capacity), v)
    return float(v[-1])


def best_fixed_price(market: Market) -> tuple[float, float]:
    """Search the price grid for the fixed price with the highest expected revenue.

    Returns ``(price, expected_revenue)``.
    """
    revenues = [fixed_price_revenue(market, p) for p in market.price_grid]
    i = int(np.argmax(revenues))
    return float(market.price_grid[i]), float(revenues[i])
