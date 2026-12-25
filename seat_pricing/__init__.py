"""Airline seat pricing simulator: compare revenue management policies on one flight."""

from .demand import Market
from .dp import DPSolution, best_fixed_price, fixed_price_revenue, solve_dp
from .policies import (
    CalendarSchedule,
    DynamicProgramming,
    FareClasses,
    FixedPrice,
    FluidResolve,
    Policy,
    ThompsonSampling,
    default_policies,
)
from .simulate import FlightResult, compare, run_experiment, run_flight, summarize

__all__ = [
    "Market", "DPSolution", "solve_dp", "best_fixed_price", "fixed_price_revenue",
    "Policy", "FixedPrice", "FareClasses", "CalendarSchedule", "FluidResolve",
    "ThompsonSampling", "DynamicProgramming", "default_policies",
    "FlightResult", "run_flight", "compare", "summarize", "run_experiment",
]
__version__ = "0.1.0"
