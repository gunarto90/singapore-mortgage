"""CPF contributions, interest and the housing usage limit."""

from dataclasses import dataclass

from engine.policy import CpfBand, CpfPolicy


@dataclass(frozen=True)
class Contribution:
    employee: float  # deducted from pay
    oa: float
    sa: float
    ma: float

    @property
    def total(self) -> float:
        return self.oa + self.sa + self.ma


def band_for(age: float, policy: CpfPolicy) -> CpfBand:
    for band in policy.age_bands:
        if age <= band.max_age:
            return band
    return policy.age_bands[-1]


def _split(wage: float, age: float, policy: CpfPolicy) -> Contribution:
    b = band_for(age, policy)
    return Contribution(employee=wage * b.employee, oa=wage * b.oa, sa=wage * b.sa, ma=wage * b.ma)


def ordinary_contribution(monthly_wage: float, age: float, policy: CpfPolicy) -> Contribution:
    """CPF on one month's salary, capped at the Ordinary Wage ceiling."""
    return _split(min(monthly_wage, policy.ow_ceiling_monthly), age, policy)


def additional_contribution(bonus: float, monthly_wage: float, age: float, policy: CpfPolicy,
                            months_worked: int = 12) -> Contribution:
    """CPF on a bonus, capped at annual ceiling minus the year's Ordinary Wages subject to CPF."""
    annual_ow = min(monthly_wage, policy.ow_ceiling_monthly) * months_worked
    cap = max(0.0, policy.annual_salary_ceiling - annual_ow)
    return _split(min(bonus, cap), age, policy)


def monthly_interest(balance: float, annual_rate: float) -> float:
    return balance * annual_rate / 12


def cpf_usage_limit(
    price: float, valuation: float, remaining_lease: float, youngest_owner_age: float, policy: CpfPolicy
) -> float:
    """Total CPF (all owners, downpayment + instalments) usable for this flat.

    Valuation Limit = min(price, valuation). If the lease ends before the youngest owner turns 95, the limit
    falls by `lease_cut_per_year` of the VL for each year short. No CPF below the minimum lease.
    """
    return min(price, valuation) * lease_factor(remaining_lease, youngest_owner_age, policy)


def lease_factor(remaining_lease: float, youngest_owner_age: float, policy: CpfPolicy) -> float:
    """Share of the full amount allowed when the lease ends before the youngest owner turns 95.
    Used for CPF use, the HDB loan LTV and the EHG (the last two reuse the CPF rule; HDB gives no formula)."""
    if remaining_lease < policy.min_lease_years:
        return 0.0
    shortfall = max(0.0, policy.lease_cover_age - (youngest_owner_age + remaining_lease))
    return max(0.0, 1 - policy.lease_cut_per_year * shortfall)
