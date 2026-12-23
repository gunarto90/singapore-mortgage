"""Buyer's Stamp Duty and Additional Buyer's Stamp Duty on a first property."""

from engine.policy import StampDutyPolicy
from engine.tiers import progressive


def dutiable_value(price: float, valuation: float) -> float:
    return max(price, valuation)


def bsd(price: float, valuation: float, policy: StampDutyPolicy) -> float:
    return progressive(dutiable_value(price, valuation), policy.bsd_tiers)


def absd(price: float, valuation: float, rate: float) -> float:
    """ABSD at `rate` (see engine.residency.absd_rate for which rate applies)."""
    return dutiable_value(price, valuation) * rate
