import numpy as np
import pytest

from engine.household import Decisions, Scenario
from engine.market import deterministic, rate_array


def test_rates_switch_after_fixed_period_counted_from_key_collection(household):
    s = Scenario(household=household, decisions=Decisions(purchase_month=6, rate_fixed=0.026,
                                                          rate_fixed_years=2, rate_float=0.03))
    rates = rate_array(s, 60)
    assert rates[6 + 1 + 23] == 0.026
    assert rates[6 + 1 + 24] == 0.03


def test_no_purchase_uses_fixed_rate_everywhere(household):
    s = Scenario(household=household, decisions=Decisions(purchase_month=None))
    assert np.all(rate_array(s, 24) == s.decisions.rate_fixed)


def test_deterministic_returns_compound_to_annual(household):
    s = Scenario(household=household)
    m = deterministic(s)
    assert len(m.etf_returns) == s.horizon_months()
    assert np.prod(1 + m.etf_returns[:12]) == pytest.approx(1 + household.etf_return)
