"""CPF housing grants for first-timer couples buying a resale flat: Family Grant, Enhanced CPF Housing Grant
(EHG) and Proximity Housing Grant (PHG). Singles, second-timers and extended families are not modelled."""

from dataclasses import dataclass

from engine.cpf import lease_factor
from engine.policy import GrantsPolicy, Policy
from engine.residency import GrantHousehold


@dataclass(frozen=True)
class Grants:
    family: float = 0.0
    ehg: float = 0.0
    phg: float = 0.0

    @property
    def total(self) -> float:
        return self.family + self.ehg + self.phg


def ehg_amount(income: float, policy: GrantsPolicy) -> float:
    """EHG for an average monthly household income; 0 above the ceiling."""
    if income > policy.ehg_income_ceiling:
        return 0.0
    for upper, grant in policy.ehg_bands:
        if income <= upper:
            return grant
    return 0.0


def grants_for(
    household: GrantHousehold | None, income: float, flat_size: str, proximity: str,
    remaining_lease: float, youngest_age: float, policy: Policy,
) -> Grants:
    g = policy.grants
    if household is None or remaining_lease <= g.min_lease_years:
        return Grants()
    phg = {"with": g.phg_with, "near": g.phg_near}.get(proximity, 0.0)
    if income > g.family_income_ceiling:
        return Grants(phg=phg)
    size = "small" if flat_size == "2-4 room" else "large"
    family = getattr(g.family_grant, f"{size}_{household}")
    # EHG needs the Family Grant first; pro-rated if the lease does not cover the youngest owner to 95.
    ehg = ehg_amount(income, g) * lease_factor(remaining_lease, youngest_age, policy.cpf)
    return Grants(family=family, ehg=ehg, phg=phg)
