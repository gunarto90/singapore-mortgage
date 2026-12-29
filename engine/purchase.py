"""What the purchase costs, when each cost is paid, and whether the loan is allowed."""

from dataclasses import dataclass, field

from engine.cpf import (Contribution, additional_contribution, cpf_usage_limit, lease_factor, monthly_interest,
                        ordinary_contribution)
from engine.grants import Grants, grants_for
from engine.household import PEOPLE, Household, Person, PersonKey, Scenario, Shocks
from engine.loan import MaxLoan, max_hdb_loan, max_loan
from engine.policy import CpfPolicy, Policy
from engine.residency import absd_rate, eligibility_reasons, grant_household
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
    cpf_limit: float                          # Valuation Limit (lease-adjusted): total CPF for this flat
    outflows: list[Outflow]
    reasons: list[str] = field(default_factory=list)   # non-empty = purchase or loan not allowed
    warnings: list[str] = field(default_factory=list)
    loan_type: str = "bank"
    grants: Grants = Grants()                 # what the household qualifies for
    grant_used: float = 0.0                   # what pays the price (the rest cannot be used)
    grant_by: dict[str, float] = field(default_factory=dict)  # owner -> grant credited to their OA and used
    cpf_required_by: dict[str, float] = field(default_factory=dict)  # HDB loan: owner -> OA that must pay the price
    cpf_withdrawal_limit: float = 0.0         # beyond cpf_limit, only from OA above the Basic Retirement Sum

    @property
    def loan_ok(self) -> bool:
        return not self.reasons


def income_at(person: Person, month: int) -> float:
    """Monthly salary after annual raises (one every 12 months, from today or from the first pay if later); zero
    before the person starts working. Loan limits, grants, CPF contributions and cash flow all read income from here."""
    if month < person.income_starts_month:
        return 0.0
    return person.gross_monthly_income * (1 + person.salary_growth) ** ((month - person.income_starts_month) // 12)


BONUS_MONTH = 11  # bonus paid in the 12th month of each simulated year
NO_CPF = Contribution(employee=0.0, oa=0.0, sa=0.0, ma=0.0)


def months_worked(person: Person, month: int) -> int:
    """Months with pay in the 12 months ending at `month`; the yearly bonus is paid in proportion."""
    return min(12, max(0, month - person.income_starts_month + 1))


def contributions(person: Person, salary: float, age: float, cp: CpfPolicy,
                  worked: int = 12) -> tuple[Contribution, Contribution]:
    """(ordinary, bonus) CPF for one month's salary and the bonus for `worked` months of the year. A foreigner has
    no CPF account."""
    if person.residency == "foreigner":
        return NO_CPF, NO_CPF
    bonus = salary * person.bonus_months * worked / 12
    return ordinary_contribution(salary, age, cp), additional_contribution(bonus, salary, age, cp, worked)


def oa_at(person: Person, key: PersonKey, month: int, shocks: Shocks, cp: CpfPolicy) -> float:
    """OA balance when `month`'s payments are made: today's OA plus contributions to `month` and interest to
    the month before, as the monthly loop credits them. Nothing draws on OA before the purchase."""
    oa = person.cpf_oa
    for t in range(month + 1):
        salary = income_at(person, t) * shocks.income_factor(key, t)
        ow, aw = contributions(person, salary, person.age + t / 12, cp, months_worked(person, t))
        oa += ow.oa + (aw.oa if t % 12 == BONUS_MONTH and salary * person.bonus_months > 0 else 0.0)
        if t < month:
            oa += monthly_interest(oa, cp.oa_rate)
    return oa


def household_income(hh: Household, month: int) -> float:
    """Average gross monthly household income for grant and HDB loan ceilings: both people (an occupier
    counts too), salary plus bonus spread over 12 months. Whether HDB counts bonuses is UNVERIFIED."""
    return sum(income_at(hh.person(k), month) * (1 + hh.person(k).bonus_months / 12) for k in PEOPLE)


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
    youngest = min(p.age for p in owners.values())
    lease = prop.remaining_lease_years - m / 12
    income = household_income(hh, m)

    reasons: list[str] = eligibility_reasons(hh, d)
    if d.loan_type == "hdb":
        ml, tenure_reasons = max_hdb_loan(price, valuation, d.tenure_years, list(owners.values()),
                                          lease_factor(lease, youngest, policy.cpf), lease, policy)
        if not any(p.residency == "citizen" for p in owners.values()):
            reasons.append("An HDB loan needs at least one owner who is a citizen.")
        if income > policy.hdb_loan.income_ceiling:
            reasons.append(f"Household income S${income:,.0f} a month is above the HDB loan ceiling of "
                           f"S${policy.hdb_loan.income_ceiling:,.0f}.")
        reasons += tenure_reasons
    else:
        ml = max_loan(price, valuation, d.tenure_years, list(owners.values()), policy.loan)

    loan = ml.amount if d.loan_amount == "max" else float(d.loan_amount)
    if loan > ml.amount + 0.5:
        reasons.append(f"{ml.binding} limit S${ml.amount:,.0f} < requested S${loan:,.0f}")
    loan = min(loan, price)

    min_cash = ml.rule.min_cash_pct * price
    option_fees = policy.fees.option_fee + policy.fees.exercise_fee  # paid in cash, part of the price

    def split(loan: float) -> tuple[float, float]:
        """(cash part, CPF-eligible part) of the downpayment up to the valuation; COV is separate, in cash."""
        on_valuation = max(0.0, min(price, valuation) - loan)
        cash = min(on_valuation, max(min_cash, option_fees))
        return cash, on_valuation - cash

    cpf_limit = cpf_usage_limit(price, valuation, lease, youngest, policy.cpf)

    # Grants: each family member (both spouses) gets an equal share, and only owners can use theirs. The EHG
    # lease cut uses the youngest family member, occupier included. Grants count against the CPF limit.
    youngest_member = min(hh.person(k).age + m / 12 for k in PEOPLE)
    grants = grants_for(grant_household(hh, d), income, prop.flat_size, d.proximity, lease, youngest_member, policy)
    owners_share = grants.total * len(owners) / len(PEOPLE)
    usable_grant = min(owners_share, cpf_limit)

    # HDB loan: each owner's OA above the amount they may keep must go into the price before the loan,
    # using the OA they will hold at the purchase month.
    required_by: dict[str, float] = {}
    if d.loan_type == "hdb":
        shocks = scenario.shocks.resolved(m)
        required_by = {k: max(0.0, oa_at(hh.person(k), k, m, shocks, policy.cpf) - policy.hdb_loan.oa_retain)
                       for k in owners}
        room = max(0.0, cpf_limit - usable_grant)
        total_required = sum(required_by.values())
        if total_required > room:
            required_by = {k: v * room / total_required for k, v in required_by.items()}

    # Grants and required OA pay the CPF-eligible part of the price first; anything left over reduces the loan.
    cash_downpayment, cpf_part = split(loan)
    excess = usable_grant + sum(required_by.values()) - cpf_part
    if excess > 0 and loan > 0:
        loan -= min(excess, loan)
        cash_downpayment, cpf_part = split(loan)
    grant_used = min(usable_grant, cpf_part)
    grant_by = {k: grant_used / len(owners) for k in owners} if grant_used > 0 else {}
    downpayment = price - loan

    key, move_in = m + 1, m + 1 + prop.reno_months
    renovation = (prop.renovation_total * (1 + prop.renovation_contingency_pct)
                  * (1 + prop.renovation_growth) ** (m / 12))
    out = [
        Outflow(m, "cov", max(0.0, price - valuation), False),
        Outflow(m, "downpayment_cash", cash_downpayment, False),
        Outflow(m, "downpayment_cpf_eligible", cpf_part, True),
        Outflow(m, "bsd", bsd(price, valuation, policy.stamp_duty), True),
        Outflow(m, "absd", absd(price, valuation, absd_rate(hh, d, policy.stamp_duty)), True),
        Outflow(m, "legal", prop.legal_fee, True),
        Outflow(m, "hdb_fees", policy.fees.hdb_fees, False),
        Outflow(m, "agent_fee", prop.agent_fee_pct * price, False),
        Outflow(key, "renovation", renovation, False),
        Outflow(move_in, "moving", policy.fees.moving, False),
    ]
    out = [o for o in out if o.amount > 0]

    warnings = []
    if ml.rule.reason:
        warnings.append(ml.rule.reason)
    for k in PEOPLE:
        p = hh.person(k)
        if m < p.income_starts_month and p.gross_monthly_income > 0:
            who = "You start" if k == "you" else "Your partner starts"
            warnings.append(f"{who} working {p.income_starts_month - m} months after the purchase, so the loan limit "
                            "and grants don't count that income.")
    if owners_share < grants.total - 0.5:
        warnings.append(f"S${grants.total - owners_share:,.0f} of grants can't be used: it belongs to the occupier spouse, and "
                        "only owners' grants pay for the flat.")
    if usable_grant < owners_share - 0.5:
        warnings.append(f"Grants are cut to S${cpf_limit:,.0f}, the most CPF can pay for this flat.")
    if usable_grant > grant_used + 0.5:
        warnings.append(f"S${usable_grant - grant_used:,.0f} of grants is unused, because the price is already "
                        "fully paid.")
    change_age = policy.cpf.cpf_change_age
    cpf_payers = [p.age for k, p in owners.items() if d.cpf_for_monthly(k)]
    if cpf_payers and max(cpf_payers) + d.tenure_years > change_age:
        warnings.append(
            f"After age {change_age:g}, CPF may pay less of the instalment than shown here, so plan for more cash. "
            f"At {change_age:g}, CPF sets part of your savings aside for retirement, which the app doesn't include."
        )
    if cpf_limit < min(price, valuation):
        warnings.append(f"CPF can pay at most S${cpf_limit:,.0f} for this flat, because its lease ends before the "
                        f"youngest owner turns {policy.cpf.lease_cover_age:g}.")

    return PurchasePlan(m, key, move_in, price, valuation, loan, ml, downpayment, cash_downpayment,
                        cpf_limit, out, reasons, warnings, loan_type=d.loan_type, grants=grants,
                        grant_used=grant_used, grant_by=grant_by, cpf_required_by=required_by,
                        cpf_withdrawal_limit=cpf_limit * (policy.cpf.withdrawal_limit_pct if d.loan_type == "bank"
                                                          else 1.0))
