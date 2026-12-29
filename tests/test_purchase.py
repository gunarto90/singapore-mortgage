import pytest

from engine.cpf import band_for
from engine.household import PEOPLE, Decisions, Property, Scenario, Shocks
from engine.market import deterministic
from engine.purchase import contributions, household_income, income_at, months_worked, oa_at, plan_purchase
from engine.simulate import simulate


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
    assert "absd" not in o  # citizen couple: 0% (the PR rate is tested with a PR owner below)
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
    assert any("After age 55, CPF may pay less" in w for w in plan_purchase(s, policy).warnings)
    later = policy.model_copy(update={"cpf": policy.cpf.model_copy(update={"cpf_change_age": 60})})
    assert not any("After age 55" in w for w in plan_purchase(s, later).warnings)


def _aged(household, you_age, partner_age):
    return household.model_copy(update={
        "you": household.you.model_copy(update={"age": you_age}),
        "partner": household.partner.model_copy(update={"age": partner_age}),
    })


def test_age_warning_uses_oldest_owner_whose_cpf_pays(household, policy):
    hh = _aged(household, 45, 30)
    on = scenario(hh, purchase_month=0, tenure_years=20)
    assert any("After age 55" in w for w in plan_purchase(on, policy).warnings)
    off = scenario(hh, purchase_month=0, tenure_years=20, cpf_for_monthly_you=False)
    assert not any("After age 55" in w for w in plan_purchase(off, policy).warnings)


def test_cov_is_not_paid_twice(household, policy):
    s = Scenario(household=household, property=Property(price=800_000, valuation=760_000),
                 decisions=Decisions(purchase_month=0))
    plan = plan_purchase(s, policy)
    o = by_label(plan)
    paid_towards_price = o["cov"].amount + o["downpayment_cash"].amount + o["downpayment_cpf_eligible"].amount
    assert paid_towards_price == pytest.approx(plan.price - plan.loan)
    assert o["cov"].amount == pytest.approx(40_000)


def _citizens(household, you="citizen", partner="citizen", you_income=4_000, partner_income=2_000):
    """Low incomes (6,000 a month, no bonus) so the household is under every grant and HDB loan ceiling."""
    return household.model_copy(update={
        "you": household.you.model_copy(update={"residency": you, "gross_monthly_income": you_income,
                                                 "bonus_months": 0}),
        "partner": household.partner.model_copy(update={"residency": partner,
                                                         "gross_monthly_income": partner_income,
                                                         "bonus_months": 0}),
    })


def test_household_income_counts_both_people_and_spreads_bonus(household):
    # you 9,000 + 2 bonus months, partner 7,000 + 1 bonus month
    assert household_income(household, 0) == pytest.approx(9_000 * 14 / 12 + 7_000 * 13 / 12)


def test_citizen_couple_pays_no_absd(household, policy):
    plan = plan_purchase(scenario(_citizens(household), purchase_month=0), policy)
    assert "absd" not in by_label(plan)


def test_sc_pr_couple_joint_pays_no_absd_but_pr_alone_does(household, policy):
    hh = _citizens(household, you="pr", partner="citizen")
    assert "absd" not in by_label(plan_purchase(scenario(hh, purchase_month=0), policy))
    solo = plan_purchase(scenario(hh, purchase_month=0, owners="solo"), policy)
    assert by_label(solo)["absd"].amount == pytest.approx(30_000)


def test_foreign_owner_is_not_feasible(household, policy):
    hh = _citizens(household, partner="foreigner")
    plan = plan_purchase(scenario(hh, purchase_month=0), policy)
    assert not plan.loan_ok and "foreigner" in plan.reasons[0]
    assert plan_purchase(scenario(hh, purchase_month=0, owners="solo"), policy).loan_ok


def test_grants_pay_the_cpf_part_of_the_downpayment(household, policy):
    plan = plan_purchase(scenario(_citizens(household), purchase_month=0), policy)
    assert plan.grants.total == 130_000          # Family 80,000 + EHG 50,000 at 6,000 a month
    o = by_label(plan)
    assert o["downpayment_cpf_eligible"].amount > 130_000
    assert plan.grant_used == 130_000
    assert plan.grant_by == {"you": 65_000, "partner": 65_000}


def test_grants_above_the_downpayment_reduce_the_loan(household, policy):
    s = Scenario(household=_citizens(household), property=Property(price=300_000),
                 decisions=Decisions(purchase_month=0, tenure_years=25))
    plan = plan_purchase(s, policy)
    # max loan 225,000 (75% LTV); 5% cash = 15,000; CPF part 60,000 < 130,000 grants -> loan cut by 70,000
    assert plan.loan == pytest.approx(155_000)
    assert by_label(plan)["downpayment_cpf_eligible"].amount == pytest.approx(130_000)
    assert plan.grant_used == pytest.approx(130_000)


def test_grants_that_cannot_be_used_are_capped_and_warned(household, policy):
    s = Scenario(household=_citizens(household), property=Property(price=100_000),
                 decisions=Decisions(purchase_month=0, loan_amount=0))
    plan = plan_purchase(s, policy)
    assert plan.loan == 0
    assert plan.grant_used == pytest.approx(100_000 - 5_000)   # all but the cash option + exercise fees
    assert any("grants" in w and "unused" in w for w in plan.warnings)


def test_solo_owner_can_use_only_their_share_of_the_grants(household, policy):
    plan = plan_purchase(scenario(_citizens(household), purchase_month=0, owners="solo"), policy)
    assert plan.grants.total == 130_000
    assert plan.grant_by == {"you": 65_000}          # the occupier spouse's half cannot be used
    assert plan.grant_used == 65_000
    assert any("occupier" in w for w in plan.warnings)


def test_grants_capped_at_the_cpf_housing_limit(household, policy):
    # 21-year lease, youngest owner 31: 43 years short of 95 -> CPF limit 14% of the price
    s = Scenario(household=_citizens(household), property=Property(price=600_000, remaining_lease_years=21),
                 decisions=Decisions(purchase_month=0))
    plan = plan_purchase(s, policy)
    assert plan.grant_used <= plan.cpf_limit + 1e-6


def test_hdb_loan_requires_oa_above_20k_each_to_be_used(household, policy):
    # example OA: you 90,000, partner 70,000, plus month 0's OA contribution, less 20,000 each
    hh = _citizens(household)
    plan = plan_purchase(scenario(hh, purchase_month=0, loan_type="hdb"), policy)
    expected = {k: oa_at(hh.person(k), k, 0, Shocks(), policy.cpf) - 20_000 for k in PEOPLE}
    assert plan.cpf_required_by == pytest.approx(expected)
    assert expected["you"] == pytest.approx(70_000 + 4_000 * band_for(32, policy.cpf).oa)
    price_on_cpf = by_label(plan)["downpayment_cpf_eligible"].amount
    assert price_on_cpf >= plan.grant_used + sum(expected.values()) - 1e-6
    bank = plan_purchase(scenario(_citizens(household), purchase_month=0), policy)
    assert bank.cpf_required_by == {}


def test_pr_couple_gets_no_grants(household, policy):
    prs = _citizens(household, you="pr", partner="pr")   # low income, so only residency rules them out
    plan = plan_purchase(scenario(prs, purchase_month=0), policy)
    assert plan.grants.total == 0 and plan.grant_used == 0
    assert by_label(plan)["absd"].amount == pytest.approx(30_000)   # PR-only owners: 5%


def test_hdb_loan_needs_no_minimum_cash(household, policy):
    plan = plan_purchase(scenario(_citizens(household), purchase_month=0, loan_type="hdb"), policy)
    assert plan.loan_ok
    assert plan.loan_type == "hdb"
    assert by_label(plan)["downpayment_cash"].amount == pytest.approx(5_000)  # option + exercise fees only
    assert "TDSR" not in plan.max_loan.limits


def test_hdb_loan_needs_a_citizen_owner(household, policy):
    prs = _citizens(household, you="pr", partner="pr")
    plan = plan_purchase(scenario(prs, purchase_month=0, loan_type="hdb"), policy)
    assert not plan.loan_ok and "citizen" in plan.reasons[0]
    hh = _citizens(household, you="pr", partner="citizen")
    assert not plan_purchase(scenario(hh, purchase_month=0, owners="solo", loan_type="hdb"), policy).loan_ok
    assert plan_purchase(scenario(hh, purchase_month=0, loan_type="hdb"), policy).loan_ok


def test_hdb_loan_income_ceiling_includes_the_occupier(household, policy):
    hh = _citizens(household, you_income=9_000, partner_income=7_500)  # 16,500 > 16,000
    plan = plan_purchase(scenario(hh, purchase_month=0, owners="solo", loan_type="hdb"), policy)
    assert not plan.loan_ok and "16,000" in plan.reasons[0]


def test_hdb_loan_tenure_over_25_years_is_not_allowed(household, policy):
    plan = plan_purchase(scenario(_citizens(household), purchase_month=0, loan_type="hdb", tenure_years=30),
                         policy)
    assert not plan.loan_ok and "25 years" in plan.reasons[0]


def test_no_income_before_the_person_starts_working(make_person):
    p = make_person(gross_monthly_income=10_000, salary_growth=0.05, income_starts_month=12)
    assert income_at(p, 11) == 0
    assert income_at(p, 12) == income_at(p, 23) == 10_000   # the profile's salary is the first pay
    assert income_at(p, 24) == pytest.approx(10_500)


def test_bonus_cpf_is_in_proportion_to_the_months_worked(make_person, policy):
    p = make_person(age=30, gross_monthly_income=6_000, bonus_months=2, income_starts_month=9)
    assert [months_worked(p, m) for m in (8, 9, 11, 20, 30)] == [0, 1, 3, 12, 12]
    full, part = (contributions(p, 6_000, 30, policy.cpf, n)[1] for n in (12, 3))
    assert full.oa == pytest.approx(12_000 * 0.23) and part.oa == pytest.approx(3_000 * 0.23)


def _partner_starts(hh, month):
    return hh.model_copy(update={"partner": hh.partner.model_copy(update={"income_starts_month": month})})


def test_buying_before_the_partner_starts_work_is_assessed_on_one_income(household, policy):
    hh = _citizens(household)                          # 4,000 + 2,000 a month
    now = plan_purchase(scenario(hh, purchase_month=0, loan_type="hdb"), policy)
    later = plan_purchase(scenario(_partner_starts(hh, 12), purchase_month=0, loan_type="hdb"), policy)
    assert now.max_loan.binding == later.max_loan.binding == "MSR"
    assert later.max_loan.amount == pytest.approx(now.max_loan.amount * 4 / 6)   # MSR on 4,000 instead of 6,000
    assert (now.grants.ehg, later.grants.ehg) == (50_000, 80_000)                # EHG assessed on 4,000
    assert any("Your partner starts working 12 months after the purchase" in w for w in later.warnings)
    assert not any("starts working" in w for w in now.warnings)


def test_buying_after_the_partner_starts_work_is_unchanged(household, policy):
    hh = _citizens(household)
    hh = hh.model_copy(update={"partner": hh.partner.model_copy(update={"salary_growth": 0})})
    now = plan_purchase(scenario(hh, purchase_month=12, loan_type="hdb"), policy)
    later = plan_purchase(scenario(_partner_starts(hh, 12), purchase_month=12, loan_type="hdb"), policy)
    assert later.max_loan.amount == pytest.approx(now.max_loan.amount)
    assert later.grants == now.grants and later.warnings == now.warnings


def test_hdb_loan_required_oa_uses_the_oa_at_the_purchase_month(household, policy):
    hh = _citizens(household)
    now = plan_purchase(scenario(hh, purchase_month=0, loan_type="hdb"), policy)
    later = plan_purchase(scenario(hh, purchase_month=24, loan_type="hdb"), policy)
    assert later.cpf_required_by["you"] > now.cpf_required_by["you"] + 20_000  # two years of OA contributions
    # oa_at matches the monthly loop: OA at the end of month 23, plus month 24's contribution
    rent = Scenario(household=hh, decisions=Decisions(purchase_month=None))
    f = simulate(rent, policy, deterministic(rent)).frame
    for k in PEOPLE:
        assert oa_at(hh.person(k), k, 24, Shocks(), policy.cpf) == pytest.approx(
            f.loc[23, f"oa_{k}"] + f.loc[24, f"oa_contrib_{k}"])
