"""What the purchase costs, when each cost is paid, and whether the loan is allowed."""

from dataclasses import dataclass, field

from engine.cpf import cpf_usage_limit
from engine.household import Person, PersonKey, Scenario
from engine.loan import MaxLoan, max_loan
from engine.policy import Policy
from engine.stamp_duty import absd, bsd


@dataclass(frozen=True)
class Outflow:
    month: int
    label: str
    amount: float
    cpf_eligible: bool

    @property
    def expensed(self) -> bool:
        """True for costs on top of the price (duties, fees, renovation); these reduce net worth."""
        return self.label not in ("cov", "downpayment_cash", "downpayment_cpf_eligible")


@dataclass(frozen=True)
class PurchasePlan:
    purchase_month: int
    key_month: int
    move_in_month: int
    price: float
    valuation: float
    loan: float
    max_loan: MaxLoan
    downpayment: float
    cash_downpayment: float
    cpf_limit: float
    outflows: list[Outflow]
    reasons: list[str] = field(default_factory=list)   # non-empty = loan not allowed
    warnings: list[str] = field(default_factory=list)

    @property
    def loan_ok(self) -> bool:
        return not self.reasons


def income_at(person: Person, month: int) -> float:
    """Monthly salary after annual raises (one raise every 12 months from today)."""
    return person.gross_monthly_income * (1 + person.salary_growth) ** (month // 12)


def person_at(person: Person, month: int) -> Person:
    return person.model_copy(update={"age": person.age + month / 12, "gross_monthly_income": income_at(person, month)})


def plan_purchase(scenario: Scenario, policy: Policy) -> PurchasePlan:
    d, prop, hh = scenario.decisions, scenario.property, scenario.household
    if d.purchase_month is None:
        raise ValueError("plan_purchase needs a purchase_month")
    m = d.purchase_month
    growth = (1 + prop.price_growth) ** (m / 12)
    price = prop.price * growth
    valuation = prop.valuation_today * growth

    owners: dict[PersonKey, Person] = {k: person_at(hh.person(k), m) for k in d.owner_keys()}
    ml = max_loan(price, valuation, d.tenure_years, list(owners.values()), policy.loan)

    reasons: list[str] = []
    loan = ml.amount if d.loan_amount == "max" else float(d.loan_amount)
    if loan > ml.amount + 0.5:
        reasons.append(f"{ml.binding} limit S${ml.amount:,.0f} < requested S${loan:,.0f}")
    loan = min(loan, price)

    downpayment = price - loan
    min_cash = ml.rule.min_cash_pct * price
    option_fees = policy.fees.option_fee + policy.fees.exercise_fee  # paid in cash, part of the price
    on_valuation = max(0.0, min(price, valuation) - loan)  # COV is paid separately, in cash
    cash_downpayment = min(on_valuation, max(min_cash, option_fees))

    key, move_in = m + 1, m + 1 + prop.reno_months
    renovation = (prop.renovation_total * (1 + prop.renovation_contingency_pct)
                  * (1 + prop.renovation_growth) ** (m / 12))
    out = [
        Outflow(m, "cov", max(0.0, price - valuation), False),
        Outflow(m, "downpayment_cash", cash_downpayment, False),
        Outflow(m, "downpayment_cpf_eligible", on_valuation - cash_downpayment, True),
        Outflow(m, "bsd", bsd(price, valuation, policy.stamp_duty), True),
        Outflow(m, "absd", absd(price, valuation, policy.stamp_duty), True),
        Outflow(m, "legal", prop.legal_fee, True),
        Outflow(m, "hdb_fees", policy.fees.hdb_fees, False),
        Outflow(m, "agent_fee", prop.agent_fee_pct * price, False),
        Outflow(key, "renovation", renovation, False),
        Outflow(move_in, "moving", policy.fees.moving, False),
    ]
    out = [o for o in out if o.amount > 0]

    youngest = min(p.age for p in owners.values())
    lease = prop.remaining_lease_years - m / 12
    cpf_limit = cpf_usage_limit(price, valuation, lease, youngest, policy.cpf)

    warnings = []
    if ml.rule.reason:
        warnings.append(ml.rule.reason)
    change_age = policy.cpf.cpf_change_age
    cpf_payers = [p.age for k, p in owners.items() if d.cpf_for_monthly(k)]
    if cpf_payers and max(cpf_payers) + d.tenure_years > change_age:
        warnings.append(
            f"Loan runs past {change_age:g} for an owner whose CPF pays the instalment; CPF changes at "
            f"{change_age:g} are not modelled, so CPF paying the instalment after that is optimistic."
        )
    if cpf_limit < min(price, valuation):
        warnings.append(f"Remaining lease does not cover the youngest owner to {policy.cpf.lease_cover_age:g}: "
                        f"CPF use capped at S${cpf_limit:,.0f}.")

    return PurchasePlan(m, key, move_in, price, valuation, loan, ml, downpayment, cash_downpayment,
                        cpf_limit, out, reasons, warnings)
