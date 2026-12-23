import pytest

from engine.household import Decisions, Property, Scenario
from engine.purchase import income_at, plan_purchase


def scenario(household, **decisions):
    return Scenario(household=household, property=Property(price=600_000), decisions=Decisions(**decisions))


def by_label(plan):
    return {o.label: o for o in plan.outflows}


def test_reference_purchase_now_joint(household, policy):
    plan = plan_purchase(scenario(household, purchase_month=0, tenure_years=25), policy)
    assert plan.loan_ok
    assert plan.max_loan.binding == "LTV"
    assert plan.loan == pytest.approx(450_000)
    assert plan.downpayment == pytest.approx(150_000)
    o = by_label(plan)
    assert o["downpayment_cash"].amount == pytest.approx(30_000)  # 5%
    assert not o["downpayment_cash"].cpf_eligible
    assert o["downpayment_cpf_eligible"].amount == pytest.approx(120_000)
    assert o["bsd"].amount == pytest.approx(12_600) and o["bsd"].cpf_eligible
    assert o["absd"].amount == pytest.approx(30_000) and o["absd"].cpf_eligible
    assert "cov" not in o  # price == valuation
    assert (plan.key_month, plan.move_in_month) == (1, 3)
    assert o["renovation"].month == 1
    assert o["renovation"].amount == pytest.approx(55_000)
    assert o["moving"].month == 3


def test_renovation_cost_grows_until_purchase(household, policy):
    prop = Property(price=600_000, renovation_growth=0.05)
    s = Scenario(household=household, property=prop, decisions=Decisions(purchase_month=24))
    o = by_label(plan_purchase(s, policy))["renovation"]
    assert o.month == 25
    assert o.amount == pytest.approx(55_000 * 1.05 ** 2)


def test_renovation_growth_defaults_to_three_percent():
    assert Property().renovation_growth == 0.03


def test_itemised_renovation_is_summed(household, policy):
    prop = Property(price=600_000, renovation_items={"carpentry": 20_000, "kitchen": 15_000, "furniture": 5_000})
    assert prop.renovation_total == 40_000
    s = Scenario(household=household, property=prop, decisions=Decisions(purchase_month=0))
    assert by_label(plan_purchase(s, policy))["renovation"].amount == pytest.approx(44_000)  # + 10% contingency


def test_single_total_still_works_without_items():
    assert Property(renovation_budget=55_000).renovation_total == 55_000


def test_items_and_total_together_are_rejected():
    with pytest.raises(ValueError, match="renovation_budget or renovation_items"):
        Property(renovation_budget=50_000, renovation_items={"carpentry": 10_000})


def test_itemised_property_survives_a_json_round_trip():
    prop = Property(renovation_items={"carpentry": 10_000})
    assert Property.model_validate_json(prop.model_dump_json()).renovation_total == 10_000
    assert Property().renovation_total == 50_000


def test_negative_renovation_item_is_rejected():
    with pytest.raises(ValueError):
        Property(renovation_items={"carpentry": -1})


def test_thirty_year_tenure_drops_to_55_ltv_and_10_pct_cash(household, policy):
    plan = plan_purchase(scenario(household, purchase_month=0, tenure_years=30), policy)
    assert plan.max_loan.rule.ltv == 0.55
    assert plan.loan == pytest.approx(0.55 * 600_000)
    assert by_label(plan)["downpayment_cash"].amount == pytest.approx(60_000)
    assert any("55% LTV" in w for w in plan.warnings)


def test_requested_loan_above_max_is_rejected(household, policy):
    plan = plan_purchase(scenario(household, purchase_month=0, loan_amount=700_000), policy)
    assert not plan.loan_ok
    assert plan.reasons[0].startswith("LTV limit S$450,000 < requested S$700,000")


def test_smaller_loan_means_bigger_downpayment(household, policy):
    plan = plan_purchase(scenario(household, purchase_month=0, loan_amount=400_000), policy)
    assert plan.loan_ok
    assert plan.downpayment == pytest.approx(200_000)


def test_solo_uses_only_your_income(household, policy):
    solo = plan_purchase(scenario(household, purchase_month=0, owners="solo"), policy)
    joint = plan_purchase(scenario(household, purchase_month=0, owners="joint"), policy)
    # you: 9,000 + 18,000/12 * 0.7 = 10,050 a month counted; MSR 30% at the 4% stress rate over 25y
    assert solo.max_loan.limits["MSR"] == pytest.approx(3_015 * 189.452_48, rel=1e-5)
    assert joint.max_loan.limits["MSR"] > solo.max_loan.limits["MSR"]


def test_cov_is_cash_only(household, policy):
    s = Scenario(household=household, property=Property(price=600_000, valuation=590_000),
                 decisions=Decisions(purchase_month=0))
    o = by_label(plan_purchase(s, policy))
    assert o["cov"].amount == pytest.approx(10_000)
    assert not o["cov"].cpf_eligible


def test_cash_downpayment_never_below_option_and_exercise_fees(household, policy):
    # S$80k flat: 5% minimum cash is S$4,000, below the S$5,000 option + exercise fees
    s = Scenario(household=household, property=Property(price=80_000), decisions=Decisions(purchase_month=0))
    plan = plan_purchase(s, policy)
    assert by_label(plan)["downpayment_cash"].amount == pytest.approx(5_000)


def test_price_grows_until_purchase(household, policy):
    plan = plan_purchase(scenario(household, purchase_month=24), policy)
    assert plan.price == pytest.approx(600_000 * 1.02 ** 2)
    assert plan.key_month == 25


def test_income_grows_every_12_months(make_person):
    p = make_person(gross_monthly_income=10_000, salary_growth=0.05)
    assert income_at(p, 11) == 10_000
    assert income_at(p, 12) == pytest.approx(10_500)


def test_short_lease_warns_and_caps_cpf(household, policy):
    s = Scenario(household=household, property=Property(price=400_000, remaining_lease_years=50),
                 decisions=Decisions(purchase_month=0))
    plan = plan_purchase(s, policy)
    # youngest owner 31 + 50 years of lease = 81, 14 years short of 95 -> 72% of the VL
    assert plan.cpf_limit == pytest.approx(400_000 * 0.72)
    assert any("lease" in w for w in plan.warnings)


def test_warning_age_comes_from_policy(household, policy):
    s = scenario(household, purchase_month=0, tenure_years=25)  # owners 32 and 31, CPF pays for both: 32 + 25 = 57
    assert any("past 55" in w and "whose CPF pays the instalment" in w for w in plan_purchase(s, policy).warnings)
    later = policy.model_copy(update={"cpf": policy.cpf.model_copy(update={"cpf_change_age": 60})})
    assert not any("whose CPF pays" in w for w in plan_purchase(s, later).warnings)


def _aged(household, you_age, partner_age):
    return household.model_copy(update={
        "you": household.you.model_copy(update={"age": you_age}),
        "partner": household.partner.model_copy(update={"age": partner_age}),
    })


def test_age_warning_uses_oldest_owner_whose_cpf_pays(household, policy):
    hh = _aged(household, 45, 30)
    on = scenario(hh, purchase_month=0, tenure_years=20)
    assert any("whose CPF pays the instalment" in w for w in plan_purchase(on, policy).warnings)
    off = scenario(hh, purchase_month=0, tenure_years=20, cpf_for_monthly_you=False)
    assert not any("whose CPF pays the instalment" in w for w in plan_purchase(off, policy).warnings)


def test_cov_is_not_paid_twice(household, policy):
    s = Scenario(household=household, property=Property(price=800_000, valuation=760_000),
                 decisions=Decisions(purchase_month=0))
    plan = plan_purchase(s, policy)
    o = by_label(plan)
    paid_towards_price = o["cov"].amount + o["downpayment_cash"].amount + o["downpayment_cpf_eligible"].amount
    assert paid_towards_price == pytest.approx(plan.price - plan.loan)
    assert o["cov"].amount == pytest.approx(40_000)
