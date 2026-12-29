"""Loan limits (bank: LTV, MSR, TDSR; HDB: LTV, MSR, tenure caps) and amortisation."""

import math
from dataclasses import dataclass

from engine.household import Person
from engine.policy import LoanPolicy, Policy


def instalment(principal: float, annual_rate: float, months: int) -> float:
    if principal <= 0 or months <= 0:
        return 0.0
    r = annual_rate / 12
    if r == 0:
        return principal / months
    return principal * r / (1 - (1 + r) ** -months)


def principal_for_instalment(payment: float, annual_rate: float, months: int) -> float:
    if payment <= 0 or months <= 0:
        return 0.0
    r = annual_rate / 12
    if r == 0:
        return payment * months
    return payment * (1 - (1 + r) ** -months) / r


def months_for_instalment(principal: float, annual_rate: float, payment: float) -> int:
    """Months needed to repay `principal` with `payment` a month (rounded up; the last payments are a little
    smaller). Assumes the payment is larger than a month's interest."""
    if principal <= 0:
        return 0
    r = annual_rate / 12
    if r == 0:
        return math.ceil(principal / payment - 1e-9)
    return math.ceil(-math.log(1 - principal * r / payment) / math.log(1 + r) - 1e-9)


@dataclass(frozen=True)
class LoanStep:
    payment: float
    interest: float
    principal: float
    balance: float  # after this payment


def loan_step(balance: float, annual_rate: float, remaining_months: int) -> LoanStep:
    """One month of an amortising loan. The payment is recomputed from the current balance and rate,
    so a rate change automatically re-amortises over the remaining months."""
    if balance <= 0 or remaining_months <= 0:
        return LoanStep(0.0, 0.0, 0.0, max(balance, 0.0))
    payment = instalment(balance, annual_rate, remaining_months)
    interest = balance * annual_rate / 12
    principal = payment - interest
    new_balance = balance - principal
    if remaining_months == 1 or new_balance < 1e-6:
        new_balance = 0.0
    return LoanStep(payment, interest, principal, new_balance)


def loan_limit_income(person: Person, policy: LoanPolicy) -> float:
    """Monthly income banks count for MSR/TDSR: salary plus bonus after the variable-income haircut."""
    bonus_monthly = person.gross_monthly_income * person.bonus_months / 12
    return person.gross_monthly_income + bonus_monthly * (1 - policy.variable_income_haircut)


def weighted_age(owners: list[Person], policy: LoanPolicy) -> float:
    incomes = [loan_limit_income(p, policy) for p in owners]
    total = sum(incomes)
    if total == 0:
        return sum(p.age for p in owners) / len(owners)
    return sum(p.age * inc for p, inc in zip(owners, incomes)) / total


@dataclass(frozen=True)
class LtvRule:
    ltv: float
    min_cash_pct: float
    reason: str  # empty when the higher LTV applies


def ltv_rule(tenure_years: int, age: float, policy: LoanPolicy) -> LtvRule:
    reasons = []
    if tenure_years > policy.ltv_high_max_tenure:
        reasons.append(f"tenure {tenure_years}y > {policy.ltv_high_max_tenure}y")
    if age + tenure_years > policy.ltv_high_max_age_plus_tenure:
        reasons.append(f"age {age:.1f} + tenure {tenure_years}y > {policy.ltv_high_max_age_plus_tenure}")
    if reasons:
        return LtvRule(policy.ltv_low, policy.min_cash_low, f"{policy.ltv_low:.0%} LTV: " + "; ".join(reasons))
    return LtvRule(policy.ltv_high, policy.min_cash_high, "")


@dataclass(frozen=True)
class MaxLoan:
    amount: float
    binding: str              # "LTV", "MSR" or "TDSR"
    limits: dict[str, float]  # each limit's loan amount
    rule: LtvRule


def max_loan(
    price: float, valuation: float, tenure_years: int, owners: list[Person], policy: LoanPolicy
) -> MaxLoan:
    rule = ltv_rule(tenure_years, weighted_age(owners, policy), policy)
    income = sum(loan_limit_income(p, policy) for p in owners)
    debt = sum(p.other_monthly_debt for p in owners)
    months = tenure_years * 12
    limits = {
        "LTV": rule.ltv * min(price, valuation),
        "MSR": principal_for_instalment(policy.msr * income, policy.stress_rate, months),
        "TDSR": principal_for_instalment(max(0.0, policy.tdsr * income - debt), policy.stress_rate, months),
    }
    binding = min(limits, key=limits.get)
    return MaxLoan(limits[binding], binding, limits, rule)


def max_hdb_loan(
    price: float, valuation: float, tenure_years: int, owners: list[Person], lease_factor: float,
    remaining_lease: float, policy: Policy,
) -> tuple[MaxLoan, list[str]]:
    """HDB concessionary loan: LTV (pro-rated for a short lease) and MSR at max(floor, HDB rate); no TDSR and
    no minimum cash. Returns the limit and why the requested tenure is not allowed (empty = allowed).
    Income is counted as for a bank loan (bonus after the variable-income haircut)."""
    h = policy.hdb_loan
    average_age = sum(p.age for p in owners) / len(owners)
    caps = {
        f"{h.max_tenure} years": h.max_tenure,
        f"{h.tenure_age_limit:g} minus the owners' average age": h.tenure_age_limit - average_age,
        f"remaining lease minus {h.lease_left_after_tenure:g} years": remaining_lease - h.lease_left_after_tenure,
    }
    reasons = [f"HDB loan tenure {tenure_years}y is longer than {name} ({cap:.1f}y)"
               for name, cap in caps.items() if tenure_years > cap + 1e-9]
    ltv = h.ltv * lease_factor
    income = sum(loan_limit_income(p, policy.loan) for p in owners)
    limits = {
        "LTV": ltv * min(price, valuation),
        "MSR": principal_for_instalment(h.msr * income, max(h.assessment_rate_floor, h.rate), tenure_years * 12),
    }
    binding = min(limits, key=limits.get)
    return MaxLoan(limits[binding], binding, limits, LtvRule(ltv, 0.0, "")), reasons
