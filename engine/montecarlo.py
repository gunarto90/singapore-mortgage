"""Random ETF return paths through the same engine. Mortgage rates stay as set in the decisions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from engine.household import Scenario
from engine.market import MarketPath, rate_array
from engine.policy import Policy
from engine.simulate import simulate


def random_paths(scenario: Scenario, n: int, seed: int) -> list[MarketPath]:
    """Monthly log-normal returns whose median compounds to the expected annual return."""
    hh = scenario.household
    months = scenario.horizon_months()
    mu = np.log1p(hh.etf_return) / 12
    sigma = hh.etf_volatility / np.sqrt(12)
    draws = np.expm1(np.random.default_rng(seed).normal(mu, sigma, size=(n, months)))
    rates = rate_array(scenario, months)
    return [MarketPath(draws[i], rates) for i in range(n)]


@dataclass(frozen=True)
class MonteCarloResult:
    percentiles: pd.DataFrame   # month, p10, p50, p90 of net worth
    breach_probability: float   # share of paths with any buffer breach or forced sale
    insolvent_probability: float


def run_monte_carlo(scenario: Scenario, policy: Policy, n: int = 2000, seed: int = 0) -> MonteCarloResult:
    paths = random_paths(scenario, n, seed)
    net_worth = np.empty((n, scenario.horizon_months()))
    breach = insolvent = 0
    for i, path in enumerate(paths):
        f = simulate(scenario, policy, path).frame
        net_worth[i] = f["net_worth"].to_numpy()
        ev = f["events"]
        breach += bool(ev.str.contains("buffer_breach|forced_sale").any())
        insolvent += bool(ev.str.contains("insolvent").any())
    p10, p50, p90 = np.percentile(net_worth, [10, 50, 90], axis=0)
    pct = pd.DataFrame({"month": np.arange(net_worth.shape[1]), "p10": p10, "p50": p50, "p90": p90})
    return MonteCarloResult(pct, breach / n, insolvent / n)
