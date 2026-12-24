"""Per-month ETF returns and mortgage rates fed into the simulation."""

from dataclasses import dataclass

import numpy as np

from engine.household import Scenario


@dataclass(frozen=True)
class MarketPath:
    etf_returns: np.ndarray  # simple return for each simulated month
    rates: np.ndarray        # annual mortgage rate in force in each simulated month


def rate_array(scenario: Scenario, months: int) -> np.ndarray:
    d = scenario.decisions
    rates = np.full(months, d.rate_fixed, dtype=float)
    if d.purchase_month is not None:
        float_from = d.purchase_month + 1 + d.rate_fixed_years * 12  # loan starts at key collection
        rates[float_from:] = d.rate_float
    return rates


def deterministic(scenario: Scenario) -> MarketPath:
    months = scenario.horizon_months()
    monthly = (1 + scenario.household.etf_return) ** (1 / 12) - 1
    return MarketPath(np.full(months, monthly), rate_array(scenario, months))
