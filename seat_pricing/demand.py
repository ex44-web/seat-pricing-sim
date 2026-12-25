"""Demand model for a single flight.

Shoppers arrive each day as a Poisson process whose rate rises toward
departure. Each shopper is either leisure or business; the business share
grows from 5% to ``business_share_end`` over the booking window. Willingness
to pay (WTP) is exponential with a segment-specific mean. A shopper buys if
the day's price is at or below their WTP and a seat is left.

Because WTP is exponential and arrivals are Poisson, the number of buyers on
day ``t`` at a fixed price ``p`` is Poisson with mean
``arrival_rate[t] * buy_prob(t, p)`` (Poisson thinning). The DP and the
fixed-price search use that fact to compute expected revenue exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Market:
    """One flight and the shoppers who might buy a seat on it.

    Parameters
    ----------
    capacity:
        Seats on the plane.
    horizon:
        Booking window in days. Day 0 is the first selling day and day
        ``horizon - 1`` is the last day before departure.
    shoppers_per_seat:
        Expected total shoppers over the window divided by capacity.
    business_share_end:
        Share of business travelers among shoppers on the final day.
    wtp_leisure, wtp_business:
        Mean willingness to pay for each segment.
    price_step:
        Spacing of the price grid used by the DP and the fixed-price search.
    """

    capacity: int = 100
    horizon: int = 60
    shoppers_per_seat: float = 2.5
    business_share_end: float = 0.7
    wtp_leisure: float = 100.0
    wtp_business: float = 500.0
    price_step: int = 10
    business_share_start: float = 0.05

    arrival_rate: np.ndarray = field(init=False, repr=False, compare=False)
    business_share: np.ndarray = field(init=False, repr=False, compare=False)
    price_grid: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.capacity < 1 or self.horizon < 1:
            raise ValueError("capacity and horizon must be positive")
        if not 0 <= self.business_share_end <= 1:
            raise ValueError("business_share_end must be between 0 and 1")

        x = np.arange(self.horizon) / (self.horizon - 1) if self.horizon > 1 else np.ones(1)
        weights = 0.5 + x  # arrivals ramp up toward departure
        rate = weights / weights.sum() * self.shoppers_per_seat * self.capacity
        share = self.business_share_start + (self.business_share_end - self.business_share_start) * x**2

        top = max(800, int(np.ceil(self.wtp_business * 2.5 / self.price_step)) * self.price_step)
        grid = np.arange(20, top + 1, self.price_step, dtype=float)

        # frozen dataclass: set derived arrays through object.__setattr__
        object.__setattr__(self, "arrival_rate", rate)
        object.__setattr__(self, "business_share", share)
        object.__setattr__(self, "price_grid", grid)

    # ------------------------------------------------------------------ #
    def buy_prob(self, t: int, price: float | np.ndarray) -> float | np.ndarray:
        """Probability that a shopper arriving on day ``t`` buys at ``price``."""
        b = self.business_share[t]
        price = np.asarray(price, dtype=float)
        return (1 - b) * np.exp(-price / self.wtp_leisure) + b * np.exp(-price / self.wtp_business)

    def expected_buyers(self, t: int, price: float | np.ndarray) -> float | np.ndarray:
        """Mean number of would-be buyers on day ``t`` at ``price`` (ignoring capacity)."""
        return self.arrival_rate[t] * self.buy_prob(t, price)

    def remaining_demand(self) -> np.ndarray:
        """Array ``R[t, i]``: expected buyers from day ``t`` to departure at grid price ``i``."""
        per_day = np.array([self.expected_buyers(t, self.price_grid) for t in range(self.horizon)])
        tail = np.cumsum(per_day[::-1], axis=0)[::-1]
        return np.vstack([tail, np.zeros(len(self.price_grid))])

    def total_demand(self, price: float) -> float:
        """Expected buyers over the whole window at a fixed ``price``."""
        return float(sum(self.expected_buyers(t, price) for t in range(self.horizon)))

    # ------------------------------------------------------------------ #
    def sample_shoppers(self, rng: np.random.Generator) -> list[np.ndarray]:
        """Draw one flight's shoppers: a list of WTP arrays, one per day.

        Every policy in a comparison should be run on the same draw
        (common random numbers) so differences come from the policy, not luck.
        """
        days = []
        for t in range(self.horizon):
            n = rng.poisson(self.arrival_rate[t])
            is_business = rng.random(n) < self.business_share[t]
            means = np.where(is_business, self.wtp_business, self.wtp_leisure)
            days.append(rng.exponential(means))
        return days
