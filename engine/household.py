"""Input models: who you are, what you buy, what you decide, what goes wrong."""

import math
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PersonKey = Literal["you", "partner"]
PEOPLE: tuple[PersonKey, PersonKey] = ("you", "partner")
CpfCap = float | Literal["max"]
Residency = Literal["citizen", "pr", "foreigner"]


class Input(BaseModel):
    """Base for every input model: unknown keys (typos) are an error, not silently ignored."""
    model_config = ConfigDict(extra="forbid")


class Person(Input):
    residency: Residency = "citizen"  # decides ABSD, HDB loan, grants and whether the flat can be bought
    age: float = Field(ge=21, le=100)
    gross_monthly_income: float = Field(ge=0)
    bonus_months: float = Field(default=0, ge=0)
    salary_growth: float = 0.03
    income_starts_month: int = Field(default=0, ge=0)   # what if: no pay before this month (0 = working now)
    cpf_oa: float = Field(default=0, ge=0)
    cpf_sa: float = Field(default=0, ge=0)
    cpf_ma: float = Field(default=0, ge=0)
    tax_reliefs_annual: float = Field(default=1000, ge=0)
    other_monthly_debt: float = Field(default=0, ge=0)


class RatingThresholds(Input):
    stretched_liquid_months: float = 3
    comfortable_liquid_months: float = 6
    stretched_instalment_share: float = 0.30
    comfortable_instalment_share: float = 0.20


class Household(Input):
    you: Person
    partner: Person
    cash: float = Field(ge=0)
    etf_value: float = Field(ge=0)
    etf_return: float = 0.065
    etf_volatility: float = Field(default=0.15, ge=0)
    etf_sell_fee_pct: float = Field(default=0.001, ge=0, lt=1)
    monthly_expenses: float = Field(ge=0)
    expense_inflation: float = 0.02
    rent: float = Field(default=3000, ge=0)
    rent_growth: float = 0.0
    buffer_months: float = Field(default=6, ge=0)
    rating: RatingThresholds = RatingThresholds()

    def person(self, key: PersonKey) -> Person:
        return self.you if key == "you" else self.partner


DEFAULT_RENOVATION = 50_000  # renovation + furnishing when neither a total nor items are given


class Property(Input):
    price: float = Field(default=600_000, gt=0)
    valuation: float | None = Field(default=None, gt=0)  # None means "same as price"
    remaining_lease_years: float = Field(default=70, gt=0, le=99)
    flat_size: Literal["2-4 room", "5-room or bigger"] = "2-4 room"  # sets the Family Grant amount
    price_growth: float = 0.02
    renovation_budget: float | None = Field(default=None, ge=0)  # one total; None = DEFAULT_RENOVATION
    # Or itemise it (e.g. {carpentry: 18000, kitchen: 12000}); the items are summed. Set one or the other.
    renovation_items: dict[str, Annotated[float, Field(ge=0)]] | None = None
    renovation_contingency_pct: float = Field(default=0.10, ge=0)
    renovation_growth: float = 0.03  # yearly rise in renovation cost until the purchase month
    reno_months: int = Field(default=2, ge=0)
    agent_fee_pct: float = Field(default=0.0, ge=0)
    legal_fee: float = Field(default=3000, ge=0)
    monthly_scc: float = Field(default=90, ge=0)
    annual_property_tax: float = Field(default=600, ge=0)
    annual_insurance: float = Field(default=100, ge=0)
    monthly_hps: float = Field(default=40, ge=0)

    @model_validator(mode="after")
    def _one_renovation_input(self) -> "Property":
        if self.renovation_items is not None and self.renovation_budget is not None:
            raise ValueError("set renovation_budget or renovation_items, not both")
        return self

    @property
    def valuation_today(self) -> float:
        return self.price if self.valuation is None else self.valuation

    @property
    def renovation_total(self) -> float:
        """Renovation + furnishing in today's prices, before contingency."""
        if self.renovation_items is not None:
            return sum(self.renovation_items.values())
        return DEFAULT_RENOVATION if self.renovation_budget is None else self.renovation_budget


class Prepayment(Input):
    """Paying off part of the loan early, from cash above the buffer and then ETFs (never CPF)."""
    amount: float = Field(gt=0)
    after_months: int = Field(default=36, ge=0)  # months after key collection
    every_year: bool = False                     # repeat each year until the loan is paid off
    keep_instalment: bool = True                 # True = same instalment, shorter loan; False = lower instalment


class Decisions(Input):
    purchase_month: int | None = Field(default=0, ge=0, le=60)  # None = keep renting (baseline)
    owners: Literal["solo", "joint"] = "joint"                  # solo = "you" own, partner is occupier
    payment_split_pct: float = Field(default=50, ge=0, le=100)  # your share; forced to 100 when solo
    tenure_years: int = Field(default=25, ge=5, le=30)
    loan_amount: float | Literal["max"] = "max"
    loan_type: Literal["bank", "hdb"] = "bank"  # hdb = HDB concessionary loan (needs a citizen owner)
    proximity: Literal["none", "near", "with"] = "none"  # to parents/children, for the Proximity Housing Grant
    cpf_downpayment_you: CpfCap = "max"
    cpf_downpayment_partner: CpfCap = "max"
    cpf_for_monthly_you: bool = True
    cpf_for_monthly_partner: bool = True
    rate_fixed: float = Field(default=0.026, ge=0)
    rate_fixed_years: int = Field(default=2, ge=0)
    rate_float: float = Field(default=0.030, ge=0)
    prepayment: Prepayment | None = None
    # Bank loans commonly charge this on early repayment during the lock-in, taken as the fixed-rate period.
    # HDB loans charge nothing.
    prepay_penalty_pct: float = Field(default=0.015, ge=0)

    @model_validator(mode="after")
    def _check_amounts(self) -> "Decisions":
        for name in ("loan_amount", "cpf_downpayment_you", "cpf_downpayment_partner"):
            value = getattr(self, name)
            if value != "max" and value < 0:
                raise ValueError(f"{name} must be >= 0 or 'max'")
        return self

    def owner_keys(self) -> list[PersonKey]:
        return ["you"] if self.owners == "solo" else ["you", "partner"]

    def share(self, key: PersonKey) -> float:
        """Fraction of each payment that `key` covers."""
        if self.owners == "solo":
            return 1.0 if key == "you" else 0.0
        you = self.payment_split_pct / 100
        return you if key == "you" else 1 - you

    def cpf_downpayment_cap(self, key: PersonKey) -> float:
        cap = self.cpf_downpayment_you if key == "you" else self.cpf_downpayment_partner
        return math.inf if cap == "max" else float(cap)

    def cpf_for_monthly(self, key: PersonKey) -> bool:
        return self.cpf_for_monthly_you if key == "you" else self.cpf_for_monthly_partner


class IncomeShock(Input):
    person: PersonKey
    factor: float = Field(ge=0)  # 0 = no income, 0.8 = 20% cut
    start_month: int = Field(ge=0)  # with Shocks.relative_to_purchase: months after the purchase month
    months: int = Field(ge=1)


class Shocks(Input):
    income: list[IncomeShock] = []
    market_crash_pct: float = Field(default=0.0, ge=0, lt=1)  # one-off ETF drop
    market_crash_month: int = 0  # with relative_to_purchase, an offset: -1 = the month before buying
    # True: the months above count from the purchase month, so the shock moves with it (sweeps, when to buy).
    relative_to_purchase: bool = False

    @model_validator(mode="after")
    def _absolute_months_not_negative(self) -> "Shocks":
        if not self.relative_to_purchase and self.market_crash_month < 0:
            raise ValueError("market_crash_month must be >= 0 unless relative_to_purchase")
        return self

    def income_factor(self, person: PersonKey, month: int) -> float:
        """Pay multiplier for `person` in `month` (absolute months: call on resolved shocks)."""
        factor = 1.0
        for s in self.income:
            if s.person == person and s.start_month <= month < s.start_month + s.months:
                factor *= s.factor
        return factor

    def resolved(self, purchase_month: int | None) -> "Shocks":
        """The same shocks in absolute months. Relative shocks count from `purchase_month` (0 when renting)."""
        if not self.relative_to_purchase:
            return self
        pm = purchase_month or 0
        return Shocks(
            income=[s.model_copy(update={"start_month": pm + s.start_month}) for s in self.income],
            market_crash_pct=self.market_crash_pct,
            market_crash_month=max(pm + self.market_crash_month, 0),
        )


class Scenario(Input):
    household: Household
    property: Property = Property()
    decisions: Decisions = Decisions()
    shocks: Shocks = Shocks()

    def horizon_months(self) -> int:
        """Months until the younger person turns 65 (at least 12)."""
        youngest = min(self.household.you.age, self.household.partner.age)
        return max(12, math.ceil((65 - youngest) * 12))

    @model_validator(mode="after")
    def _purchase_inside_horizon(self) -> "Scenario":
        pm = self.decisions.purchase_month
        if pm is not None and pm + 1 >= self.horizon_months():
            raise ValueError("purchase_month must fall inside the simulation horizon")
        return self


def load_household(path: Path | str) -> Household:
    with open(path) as f:
        return Household.model_validate(yaml.safe_load(f))


PROFILE_HEADER = ("# Your household profile, saved from the app. It stays on this computer: private_data/ is\n"
                  "# git-ignored. Edit it here or with 'Edit your profile' in the app.\n")


def save_household(household: Household, path: Path | str) -> None:
    """Write the household as YAML that load_household reads back unchanged; creates the folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PROFILE_HEADER + yaml.safe_dump(household.model_dump(), sort_keys=False))
