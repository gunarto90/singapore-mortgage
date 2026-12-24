"""Progressive tier calculation shared by stamp duty and income tax."""

from engine.policy import Tier


def progressive(amount: float, tiers: list[Tier]) -> float:
    """Sum of rate x slice for each tier. Tiers are (upper bound or None, rate), ascending."""
    total = 0.0
    lower = 0.0
    for upper, rate in tiers:
        if amount <= lower:
            break
        top = amount if upper is None else min(amount, upper)
        total += (top - lower) * rate
        if upper is None:
            break
        lower = upper
    return total
