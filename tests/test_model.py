import numpy as np
import pytest

from seat_pricing import (
    FareClasses, Market, best_fixed_price, compare, default_policies,
    fixed_price_revenue, run_experiment, solve_dp,
)
from seat_pricing.policies import protection_level

SMALL = dict(capacity=30, horizon=20, shoppers_per_seat=2.5)


@pytest.fixture(scope="module")
def small():
    m = Market(**SMALL)
    return m, solve_dp(m), best_fixed_price(m)


def test_arrivals_match_shoppers_per_seat():
    m = Market(capacity=80, shoppers_per_seat=3)
    assert m.arrival_rate.sum() == pytest.approx(240)
    assert np.all(np.diff(m.arrival_rate) > 0)  # demand ramps toward departure


def test_shopper_draw_is_reproducible():
    m = Market(**SMALL)
    a = m.sample_shoppers(np.random.default_rng(7))
    b = m.sample_shoppers(np.random.default_rng(7))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_dp_beats_every_fixed_price(small):
    m, dp, (p, rev) = small
    assert dp.expected_revenue >= rev - 1e-6
    for price in m.price_grid[::5]:
        assert dp.expected_revenue >= fixed_price_revenue(m, price) - 1e-6


def test_dp_price_falls_as_seats_pile_up(small):
    m, dp, _ = small
    # with more seats left on the same day, the optimal price should not rise
    diffs = np.diff(dp.policy[:, 1:], axis=1)
    assert (diffs <= m.price_step + 1e-9).all()
    assert dp.policy[-1, 1] >= dp.policy[0, -1]


def test_exact_fixed_price_matches_simulation(small):
    m, _, (p, rev) = small
    from seat_pricing import FixedPrice
    sim = compare(m, [FixedPrice(p)], runs=1500, seed=3)["revenue"]
    assert sim.mean() == pytest.approx(rev, rel=3 * sim.std() / np.sqrt(len(sim)) / rev + 0.005)


def test_dp_matches_simulation(small):
    m, dp, (p, _) = small
    from seat_pricing import DynamicProgramming
    sim = compare(m, [DynamicProgramming(dp)], runs=1500, seed=4)["revenue"]
    assert sim.mean() == pytest.approx(dp.expected_revenue, rel=0.02)


def test_no_policy_beats_dp_on_average(small):
    m, dp, (p, _) = small
    res = compare(m, default_policies(m, dp, p), runs=400, seed=5)
    means = res.groupby("policy")["revenue"].mean()
    se = res.groupby("policy")["revenue"].std() / np.sqrt(400)
    assert (means <= means["Optimal (DP)"] + 3 * se).all()


def test_flights_never_oversell(small):
    m, dp, (p, _) = small
    res = compare(m, default_policies(m, dp, p), runs=50, seed=6)
    assert res["seats_sold"].between(0, m.capacity).all()


def test_protection_levels():
    assert protection_level(0, 0.5) == 0
    assert protection_level(20, 0.2) > protection_level(20, 0.8)  # cheaper low fare -> protect more
    fc = FareClasses(Market())
    assert 0 <= fc.protect_top <= fc.protect_top_two <= Market().capacity
    assert fc.fares[0] < fc.fares[1] < fc.fares[2]


def test_run_experiment_summary():
    summary, results, dp, price = run_experiment(Market(**SMALL), runs=40, seed=1)
    assert len(summary) == 6
    assert summary.loc["Optimal (DP)", "share_of_optimal"] == pytest.approx(1.0)
    assert summary["load_factor"].between(0, 1).all()
