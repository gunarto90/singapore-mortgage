import pytest

from engine.loan import (
    instalment,
    loan_limit_income,
    loan_step,
    ltv_rule,
    max_hdb_loan,
    max_loan,
    months_for_instalment,
    principal_for_instalment,
    weighted_age,
)


def test_instalment_known_values():
    assert instalment(450_000, 0.0255, 360) == pytest.approx(1789.76, abs=0.01)
    assert instalment(450_000, 0.0255, 300) == pytest.approx(2030.13, abs=0.01)


def test_zero_rate_and_zero_principal():
    assert instalment(120_000, 0.0, 120) == pytest.approx(1000)
    assert instalment(0, 0.03, 120) == 0.0
    assert principal_for_instalment(1000, 0.0, 120) == pytest.approx(120_000)


def test_principal_for_instalment_inverts_instalment():
    p = principal_for_instalment(2400, 0.04, 300)
    assert p == pytest.approx(454_685.96, abs=0.01)
    assert instalment(p, 0.04, 300) == pytest.approx(2400)


def _run(balance, rates):
    total_interest = 0.0
    payments = []
    n = len(rates)
    for i, rate in enumerate(rates):
        step = loan_step(balance, rate, n - i)
        total_interest += step.interest
        payments.append(step.payment)
        balance = step.balance
    return balance, total_interest, payments


def test_balance_reaches_zero_at_maturity():
    balance, interest, payments = _run(450_000, [0.0255] * 300)
    assert balance == 0.0
    assert payments[0] == pytest.approx(2030.13, abs=0.01)
    assert interest == pytest.approx(2030.1253 * 300 - 450_000, abs=1)


def test_rate_change_recomputes_instalment():
    rates = [0.026] * 24 + [0.035] * 276
    balance, _, payments = _run(500_000, rates)
    assert balance == 0.0
    assert payments[24] > payments[23]
    assert payments[25] == pytest.approx(payments[24])


def test_ltv_high_at_25_years_and_young(policy):
    rule = ltv_rule(25, 35, policy.loan)
    assert (rule.ltv, rule.min_cash_pct, rule.reason) == (0.75, 0.05, "")


def test_ltv_low_when_tenure_over_25(policy):
    rule = ltv_rule(26, 30, policy.loan)
    assert (rule.ltv, rule.min_cash_pct) == (0.55, 0.10)
    assert "tenure 26y > 25y" in rule.reason


def test_ltv_low_when_age_plus_tenure_over_65(policy):
    rule = ltv_rule(25, 40.5, policy.loan)
    assert rule.ltv == 0.55
    assert "age 40.5" in rule.reason


def test_bonus_haircut(make_person, policy):
    p = make_person(gross_monthly_income=12_000, bonus_months=2)
    # 12,000 + (24,000 / 12) * 0.7
    assert loan_limit_income(p, policy.loan) == pytest.approx(13_400)


def test_weighted_age_by_income(make_person, policy):
    a = make_person(age=30, gross_monthly_income=9_000)
    b = make_person(age=40, gross_monthly_income=3_000)
    assert weighted_age([a, b], policy.loan) == pytest.approx(32.5)


def test_max_loan_msr_binds_for_modest_income(make_person, policy):
    owner = make_person(age=30, gross_monthly_income=7_000)
    ml = max_loan(600_000, 600_000, 25, [owner], policy.loan)
    assert ml.limits["LTV"] == pytest.approx(450_000)
    assert ml.limits["MSR"] == pytest.approx(397_850.21, abs=0.01)
    assert ml.binding == "MSR"
    assert ml.amount == ml.limits["MSR"]


def test_max_loan_tdsr_counts_other_debt(make_person, policy):
    owner = make_person(age=30, gross_monthly_income=8_000, other_monthly_debt=3_000)
    ml = max_loan(600_000, 600_000, 25, [owner], policy.loan)
    # 0.55 * 8000 - 3000 = 1400 per month at the 4% stress rate
    assert ml.binding == "TDSR"
    assert ml.amount == pytest.approx(principal_for_instalment(1_400, 0.04, 300))


def test_max_loan_ltv_binds_for_two_incomes_and_uses_valuation(make_person, policy):
    a = make_person(age=30, gross_monthly_income=9_000)
    b = make_person(age=30, gross_monthly_income=7_000)
    ml = max_loan(600_000, 590_000, 25, [a, b], policy.loan)
    assert ml.binding == "LTV"
    assert ml.amount == pytest.approx(0.75 * 590_000)


def test_hdb_loan_ltv_and_msr_at_floor_rate(make_person, policy):
    owner = make_person(age=30, gross_monthly_income=5_000)
    ml, reasons = max_hdb_loan(600_000, 590_000, 25, [owner], 1.0, 70, policy)
    assert reasons == []
    assert ml.limits["LTV"] == pytest.approx(0.75 * 590_000)
    # MSR 30% of 5,000 at the 3.0% floor (HDB rate 2.6% is lower) over 25 years; no TDSR
    assert ml.limits["MSR"] == pytest.approx(principal_for_instalment(1_500, 0.03, 300))
    assert "TDSR" not in ml.limits
    assert ml.binding == "MSR"
    assert ml.rule.min_cash_pct == 0.0


def test_hdb_loan_ltv_cut_for_short_lease(make_person, policy):
    owner = make_person(age=30, gross_monthly_income=20_000)
    ml, _ = max_hdb_loan(600_000, 600_000, 20, [owner], 0.72, 50, policy)
    assert ml.limits["LTV"] == pytest.approx(0.75 * 0.72 * 600_000)


@pytest.mark.parametrize("tenure, ages, lease, phrase", [
    (30, (30, 30), 70, "25 years"),
    (25, (45, 45), 70, "65 minus"),      # 65 - 45 = 20 < 25
    (25, (30, 30), 40, "lease"),         # 40 - 20 = 20 < 25
])
def test_hdb_loan_tenure_caps(make_person, policy, tenure, ages, lease, phrase):
    owners = [make_person(age=a, gross_monthly_income=6_000) for a in ages]
    _, reasons = max_hdb_loan(600_000, 600_000, tenure, owners, 1.0, lease, policy)
    assert reasons and phrase in reasons[0]


def test_hdb_tenure_uses_plain_average_age(make_person, policy):
    owners = [make_person(age=50, gross_monthly_income=1_000), make_person(age=30, gross_monthly_income=20_000)]
    _, reasons = max_hdb_loan(600_000, 600_000, 25, owners, 1.0, 70, policy)
    assert reasons == []   # average age 40: 65 - 40 = 25; an income-weighted age would be about 31
    _, reasons = max_hdb_loan(600_000, 600_000, 25, owners[:1] * 2, 1.0, 70, policy)
    assert reasons


def test_months_for_instalment_inverts_instalment():
    pay = instalment(300_000, 0.03, 240)
    assert months_for_instalment(300_000, 0.03, pay) == 240
    assert months_for_instalment(250_000, 0.03, pay) < 240   # less owed, same payment: done sooner
    assert months_for_instalment(120_000, 0.0, 1000) == 120
    assert months_for_instalment(0, 0.03, 1000) == 0
