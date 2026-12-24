"""Typed view of policy/sg_2026.yaml. Values only; rule logic lives in the other engine modules."""

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, model_validator

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "policy" / "sg_2026.yaml"

# A tier/bracket is (upper bound or None for "no bound", rate).
Tier = tuple[float | None, float]


class LoanPolicy(BaseModel):
    ltv_high: float
    ltv_low: float
    min_cash_high: float
    min_cash_low: float
    ltv_high_max_tenure: int
    ltv_high_max_age_plus_tenure: int
    max_tenure: int
    msr: float
    tdsr: float
    stress_rate: float
    variable_income_haircut: float


class StampDutyPolicy(BaseModel):
    bsd_tiers: list[Tier]
    absd_pr_first: float
    absd_sc_first: float


class HdbLoanPolicy(BaseModel):
    rate: float
    ltv: float
    max_tenure: int
    tenure_age_limit: float
    lease_left_after_tenure: float
    msr: float
    assessment_rate_floor: float
    income_ceiling: float
    oa_retain: float


class FamilyGrant(BaseModel):
    small_sc_sc: float
    small_sc_pr: float
    large_sc_sc: float
    large_sc_pr: float


class GrantsPolicy(BaseModel):
    min_lease_years: float
    family_income_ceiling: float
    family_grant: FamilyGrant
    ehg_income_ceiling: float
    ehg_bands: list[tuple[float, float]]  # (income up to, grant), ascending income
    phg_with: float
    phg_near: float


class CpfBand(BaseModel):
    max_age: float
    employee: float
    total: float
    oa: float
    sa: float
    ma: float

    @model_validator(mode="after")
    def _shares_add_up(self) -> "CpfBand":
        if abs(self.oa + self.sa + self.ma - self.total) > 1e-9:
            raise ValueError(f"CPF band up to age {self.max_age}: oa + sa + ma != total")
        return self


class CpfPolicy(BaseModel):
    ow_ceiling_monthly: float
    annual_salary_ceiling: float
    oa_rate: float
    sa_rate: float
    ma_rate: float
    accrued_interest_rate: float
    min_lease_years: float
    lease_cover_age: float
    lease_cut_per_year: float
    cpf_change_age: float
    withdrawal_limit_pct: float
    basic_retirement_sum: float
    retirement_sum_growth: float
    age_bands: list[CpfBand]


class IncomeTaxPolicy(BaseModel):
    brackets: list[Tier]


class FeesPolicy(BaseModel):
    option_fee: float
    exercise_fee: float
    hdb_fees: float
    moving: float


class Policy(BaseModel):
    checked_on: date
    loan: LoanPolicy
    stamp_duty: StampDutyPolicy
    hdb_loan: HdbLoanPolicy
    grants: GrantsPolicy
    cpf: CpfPolicy
    income_tax: IncomeTaxPolicy
    fees: FeesPolicy


def load_policy(path: Path | str = DEFAULT_POLICY_PATH) -> Policy:
    with open(path) as f:
        return Policy.model_validate(yaml.safe_load(f))
