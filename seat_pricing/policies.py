"""Pricing policies.

Every policy follows the same small interface so the simulator can treat them
alike:

    reset(rng)                    start of a new flight
    price(seats_left, t) -> float price to post on day t
    update(price, sold)           observe the day's sales

Only the learning policy uses ``rng`` and ``update``; the others ignore them.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import poisson

from .demand import Market
from .dp import DPSolution


class Policy:
    name = "policy"

    def reset(self, rng: np.random.Generator) -> None:  # noqa: B027 - optional hook
        pass

    def price(self, seats_left: int, t: int) -> float:
        raise NotImplementedError

    def update(self, price: float, sold: int) -> None:  # noqa: B027 - optional hook
        pass


class FixedPrice(Policy):
    """One price for the whole booking window."""

    name = "Best fixed price"

    def __init__(self, price: float):
        self.p = float(price)

    def price(self, seats_left, t):
        return self.p


# ---------------------------------------------------------------------- #
def protection_level(mean_demand: float, fare_ratio: float) -> int:
    """Littlewood's rule: protect y seats where P(D_high > y) <= fare_low / fare_high."""
    if mean_demand <= 0:
        return 0
    return int(poisson.ppf(1 - fare_ratio, mean_demand))


class FareClasses(Policy):
    """Three nested fare classes with EMSR-b booking limits.

    The cheapest fare whose booking limit is still open is offered.
    """

    name = "Fare classes"

    def __init__(self, market: Market, fares: tuple[float, float, float] | None = None):
        if fares is None:
            r = lambda x: max(29, round(x / 10) * 10 - 1)  # noqa: E731 - prices like $299
            fares = (r(0.9 * market.wtp_leisure),
                     r((market.wtp_leisure + market.wtp_business) / 2),
                     r(1.1 * market.wtp_business))
        self.fares = tuple(float(f) for f in fares)
        low, mid, high = self.fares
        d_high = market.total_demand(high)
        d_mid = max(0.0, market.total_demand(mid) - d_high)
        # protect seats for the top fare against the middle fare
        self.protect_top = min(market.capacity, protection_level(d_high, mid / high))
        # EMSR-b: treat the top two classes as one with a demand-weighted fare
        weighted = (high * d_high + mid * d_mid) / (d_high + d_mid) if d_high + d_mid > 0 else high
        self.protect_top_two = min(market.capacity,
                                   max(self.protect_top, protection_level(d_high + d_mid, low / weighted)))

    def price(self, seats_left, t):
        if seats_left > self.protect_top_two:
            return self.fares[0]
        if seats_left > self.protect_top:
            return self.fares[1]
        return self.fares[2]


class CalendarSchedule(Policy):
    """Price rises weekly on a fixed calendar, ignoring sales."""

    name = "Calendar schedule"

    def __init__(self, market: Market, base_price: float, start=0.7, end=2.1, step_days=7):
        self.base, self.T = base_price, market.horizon
        self.start, self.end, self.step = start, end, step_days

    def price(self, seats_left, t):
        stepped = (t // self.step) * self.step
        frac = stepped / max(1, self.T - 1)
        return max(20.0, round(self.base * (self.start + (self.end - self.start) * frac)))


class FluidResolve(Policy):
    """Re-solve a deterministic (fluid) problem every day.

    Picks the price maximizing ``p * min(expected remaining demand at p, seats left)``.
    Knows the demand model but ignores randomness.
    """

    name = "Re-solving (fluid)"

    def __init__(self, market: Market):
        self.grid = market.price_grid
        self.remaining = market.remaining_demand()

    def price(self, seats_left, t):
        revenue = self.grid * np.minimum(self.remaining[t], seats_left)
        return float(self.grid[int(np.argmax(revenue))])


class ThompsonSampling(Policy):
    """Learns demand while pricing; knows nothing about the demand model.

    Keeps a Gamma posterior on daily sales at each candidate price and each day
    picks the price maximizing ``p * min(sampled daily sales, seats_left / days_left)``.
    """

    name = "Learning (Thompson)"

    def __init__(self, market: Market, arms: np.ndarray | None = None, prior_shape=1.0, prior_rate=1.0):
        if arms is None:  # ten prices spread across a plausible range
            lo, hi = 0.6 * market.wtp_leisure, 1.5 * market.wtp_business
            arms = np.round(lo * (hi / lo) ** (np.arange(10) / 9) / 5) * 5
        self.arms = np.asarray(arms, dtype=float)
        self.T = market.horizon
        self.prior = (prior_shape, prior_rate)
        self.reset(np.random.default_rng(0))

    def reset(self, rng):
        self.rng = rng
        self.shape = np.full(len(self.arms), self.prior[0])
        self.rate = np.full(len(self.arms), self.prior[1])
        self.last = 0

    def price(self, seats_left, t):
        sampled = self.rng.gamma(self.shape, 1.0 / self.rate)
        pace = seats_left / (self.T - t)
        self.last = int(np.argmax(self.arms * np.minimum(sampled, pace)))
        return float(self.arms[self.last])

    def update(self, price, sold):
        self.shape[self.last] += sold
        self.rate[self.last] += 1


class DynamicProgramming(Policy):
    """The optimal policy from backward induction (needs the true demand model)."""

    name = "Optimal (DP)"

    def __init__(self, solution: DPSolution):
        self.table = solution.policy

    def price(self, seats_left, t):
        return float(self.table[t, seats_left])


def default_policies(market: Market, dp: DPSolution, fixed_price: float) -> list[Policy]:
    """The six policies compared in the prototype, in display order."""
    return [
        FixedPrice(fixed_price),
        FareClasses(market),
        CalendarSchedule(market, fixed_price),
        FluidResolve(market),
        ThompsonSampling(market),
        DynamicProgramming(dp),
    ]


__all__ = [
    "Policy", "FixedPrice", "FareClasses", "CalendarSchedule", "FluidResolve",
    "ThompsonSampling", "DynamicProgramming", "default_policies", "protection_level",
]
