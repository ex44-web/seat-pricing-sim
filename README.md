# Airline Seat Pricing Simulator

**[Try the live app →](https://seat-pricing-sim.streamlit.app)**

How much revenue does an airline leave on the table by charging one fixed price? This project simulates a single flight, from the first booking day to departure, and compares six pricing policies on the **same** randomly generated shoppers. That ranges from a fixed fare to a provably optimal dynamic programming policy.

![Share of optimal revenue by policy](figures/share_of_optimal.png)

**Headline (default settings, 500 simulated flights):** optimal dynamic pricing earns about **10% more** than the best fixed price. Three nested fare classes with booking limits recover most of that gap (**97% of optimal**) without ever changing a fare day to day.

## The question

A flight has a fixed number of seats and a deadline. Leisure travelers book early and are price-sensitive; business travelers book late and will pay more. A fixed price either sells out early to people who would have paid less, or flies with empty seats. How close can simple, practical policies get to the best possible one, and when does pricing that responds to sales matter most?

## The model

| Piece | Assumption |
|---|---|
| Seats and window | 100 seats, 60-day booking window (configurable) |
| Arrivals | Poisson each day, rate rising toward departure; 2.5 shoppers per seat in total |
| Segments | Business share grows from 5% to 70% by the final day |
| Willingness to pay | Exponential, mean $100 (leisure) and $500 (business) |
| Purchase rule | Buy if price ≤ willingness to pay and a seat is left |

Because arrivals are Poisson and willingness to pay is exponential, buyers on a day at a fixed price are themselves Poisson (thinning). This lets the dynamic program and the fixed-price search compute expected revenue **exactly** instead of by simulation. The tests check that the exact numbers agree with the Monte Carlo results.

## The six policies

| Policy | Knows demand? | Idea |
|---|---|---|
| Best fixed price | Yes | One price all window, chosen by exact search over a $10 grid |
| Fare classes | Yes | Three fares with nested booking limits from EMSR-b (Littlewood's rule generalized) |
| Calendar schedule | Partly | Price steps up weekly from 70% to 210% of the fixed price, ignoring sales |
| Re-solving (fluid) | Yes | Each day, re-pick the price that maximizes revenue if demand arrived exactly at its expected level |
| Learning (Thompson sampling) | **No** | Gamma posterior on daily sales at ten candidate prices; learns during the flight |
| Optimal (DP) | Yes | Backward induction over (day, seats left); the benchmark no policy can beat in expectation |

## Findings

| Policy | Mean revenue | Share of optimal | Seats sold |
|---|---:|---:|---:|
| Optimal (DP) | $17,444 | 100% | 66% |
| Fare classes | $16,850 | 97% | 80% |
| Re-solving (fluid) | $15,837 | 91% | 35% |
| Calendar schedule | $15,826 | 91% | 31% |
| Best fixed price ($330) | $15,786 | 90% | 48% |
| Learning (Thompson) | $14,467 | 83% | 60% |

1. **Fare classes are the practical winner.** Protecting seats for late, high-value buyers captures most of the value of full dynamic pricing. This helps explain why airlines ran on fare classes for decades before real-time pricing.
2. **Ignoring randomness is costly.** The fluid re-solving heuristic knows the true demand model but plans as if demand were certain. It prices too high, flies two-thirds empty, and barely beats a fixed price.
3. **The optimal policy charges less early, not just more late.** It starts near $110 to fill seats with leisure travelers, then climbs as seats run out and departure nears.
4. **Learning has a real cost.** Starting from zero knowledge, Thompson sampling gives up 17% of optimal revenue on a single flight. Pooling what it learns across flights is the obvious next step.

![Optimal price by day and seats left](figures/dp_price_heatmap.png)

![One flight replayed under every policy](figures/replay_one_flight.png)

## Interactive app

`app.py` is a Streamlit app on top of the package. Change the flight and demand settings, then compare policies, replay any single flight, explore the optimal-price heatmap and run a demand sensitivity analysis.

```bash
pip install -r requirements.txt
streamlit run app.py
```

To deploy it for free, push this repo to GitHub and create an app on [Streamlit Community Cloud](https://streamlit.io/cloud) pointing at `app.py`.

## Project structure

```
seat_pricing/
  demand.py      Market: arrivals, segments, willingness to pay, shopper draws
  dp.py          exact DP solver, fixed-price evaluation and search
  policies.py    the six policies behind one interface: reset / price / update
  simulate.py    Monte Carlo runs with common random numbers, summary table
tests/           correctness checks (DP ≥ every policy, exact = simulated, no overselling, ...)
examples/        compare_policies.py: prints the summary and saves figures/
app.py           Streamlit app
```

Every policy implements the same three methods, so adding a new one is a small class:

```python
from seat_pricing import Market, Policy, compare, summarize

class HalfOffLastWeek(Policy):
    name = "Half off last week"
    def price(self, seats_left, t):
        return 150 if t >= 53 else 300

m = Market()
print(summarize(compare(m, [HalfOffLastWeek()], runs=200), m))
```

## Run it

```bash
pip install -e ".[dev]"
pytest                                 # 10 tests, ~7 s
python examples/compare_policies.py    # summary table + charts in figures/
```

Try other markets by passing parameters, e.g. `Market(capacity=150, shoppers_per_seat=4, business_share_end=0.3)`.

## Limitations and next steps

- One flight, one cabin, no cancellations, no-shows or overbooking.
- Shoppers don't strategically wait for price drops, and there are no competing flights.
- Willingness to pay is exponential, which keeps the math exact but has a thinner tail than real business demand.
- Next: a learner that carries knowledge across flights, and overbooking with no-shows.
