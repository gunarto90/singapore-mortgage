import numpy as np

from engine.household import Decisions, Scenario
from engine.market import deterministic
from engine.montecarlo import random_paths, run_monte_carlo
from engine.simulate import simulate


def test_zero_volatility_matches_deterministic(household, policy):
    flat = household.model_copy(update={"etf_volatility": 0.0})
    s = Scenario(household=flat, decisions=Decisions(purchase_month=6))
    det = simulate(s, policy, deterministic(s)).frame["net_worth"].to_numpy()
    mc = run_monte_carlo(s, policy, n=3, seed=1)
    np.testing.assert_allclose(mc.percentiles["p50"].to_numpy(), det, rtol=1e-9)
    np.testing.assert_allclose(mc.percentiles["p10"].to_numpy(), det, rtol=1e-9)


def test_seeded_runs_are_reproducible(household):
    s = Scenario(household=household)
    a = random_paths(s, 2, seed=7)
    b = random_paths(s, 2, seed=7)
    np.testing.assert_array_equal(a[0].etf_returns, b[0].etf_returns)
    assert not np.array_equal(a[0].etf_returns, a[1].etf_returns)


def test_percentiles_ordered_and_probabilities_in_range(household, policy):
    s = Scenario(household=household, decisions=Decisions(purchase_month=0))
    mc = run_monte_carlo(s, policy, n=30, seed=0)
    last = mc.percentiles.iloc[-1]
    assert last["p10"] <= last["p50"] <= last["p90"]
    assert 0 <= mc.breach_probability <= 1
    assert 0 <= mc.insolvent_probability <= 1
