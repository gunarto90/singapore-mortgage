"""Buyer's Stamp Duty and Additional Buyer's Stamp Duty for a PR first property."""

from engine.policy import StampDutyPolicy
from engine.tiers import progressive


def dutiable_value(price: float, valuation: float) -> float:
    return max(price, valuation)


def bsd(price: float, valuation: float, policy: StampDutyPolicy) -> float:
    return progressive(dutiable_value(price, valuation), policy.bsd_tiers)


def absd(price: float, valuation: float, policy: StampDutyPolicy) -> float:
    # Both buyers are PRs buying a first property; joint purchase uses the highest rate, which is the same.
    return dutiable_value(price, valuation) * policy.absd_pr_first
