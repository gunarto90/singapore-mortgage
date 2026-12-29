import math

import pytest

from engine.household import Decisions, Prepayment, Property, Scenario
from engine.questions import (
    Build, Sources, affordability_grid, by_source, costs, max_price, money_left, money_needed, ownership, prepayment_effect,
    TodaySplit, rating_at, saving_plan, today_split, when_to_buy, with_price_and_renovation,
)
from engine.scenarios import run


def scenario(household, prop=None, **decisions):
    return Scenario(household=household, property=prop or Property(price=600_000),
                    decisions=Decisions(**{"purchase_month": 0, **decisions}))


def _citizens_low_income(household):
    return household.model_copy(update={
        "you": household.you.model_copy(update={"gross_monthly_income": 4_000, "bonus_months": 0}),
        "partner": household.partner.model_copy(update={"gross_monthly_income": 2_000, "bonus_months": 0}),
    })


def test_costs_list_the_price_and_every_cost_on_top(household, policy):
    result, _, _ = run(scenario(household, prop=Property(price=600_000, agent_fee_pct=0.01)), policy)
    c = costs(result)
    assert c.price == 600_000 and c.cov == 0
    assert c.items == pytest.approx({"Buyer's stamp duty": 12_600, "Legal fees": 3_000, "HDB fees": 500,
                                     "Buyer's agent fee": 6_000,
                                     "Renovation + furnishing (with contingency)": 55_000, "Moving": 1_500})
    assert c.total == pytest.approx(600_000 + 78_600)


def test_costs_are_fully_paid_by_loan_grants_cpf_and_cash(household, policy):
    for s in (scenario(household), scenario(household, purchase_month=12, owners="solo"),
              scenario(_citizens_low_income(household), loan_type="hdb"),
              scenario(household, prop=Property(price=600_000, valuation=570_000))):
        c = costs(run(s, policy)[0])
        assert sum(c.paid_by.values()) == pytest.approx(c.total)
    assert c.cov == pytest.approx(30_000)   # last case: price above valuation


def test_money_needed_now_splits_cash_only_from_cpf_payable(household, policy):
    s = scenario(household)
    result, baseline, _ = run(s, policy)
    need = money_needed(result, baseline, s)
    # 5% cash 30,000 + HDB fees 500 + renovation 55,000 + moving 1,500; CPF: 120,000 + BSD 12,600 + legal 3,000
    assert need.cash_only == pytest.approx(87_000)
    assert need.cpf_payable == pytest.approx(135_600)
    assert need.from_cpf == pytest.approx(135_600)       # the example's OA covers all of it
    assert (need.have_cash, need.have_etf) == (household.cash, household.etf_value)
    assert need.have_cpf == household.you.cpf_oa + household.partner.cpf_oa
    assert need.cash_needed == pytest.approx(87_000 + need.buffer)
    assert need.spare_cash == pytest.approx(need.have_liquid - need.cash_needed)
    # 87,000 must be cash: cash above the buffer goes first, ETFs are sold for the rest
    assert need.cash_to_pay == pytest.approx(result.upfront["cash"] + result.upfront["etf"])
    assert need.etf_to_sell == pytest.approx(87_000 - (household.cash - need.buffer))
    assert need.cash_to_use + need.etf_to_sell == pytest.approx(87_000)


def test_etf_to_sell_is_zero_with_enough_cash_and_capped_at_holdings(household, policy):
    for cash, etf, expected in ((500_000, 200_000, 0.0), (0, 20_000, 20_000)):
        hh = household.model_copy(update={"cash": cash, "etf_value": etf})
        s = scenario(hh)
        result, baseline, _ = run(s, policy)
        assert money_needed(result, baseline, s).etf_to_sell == pytest.approx(expected)


def test_ownership_adds_up_to_price_interest_and_running_costs(household, policy):
    for s in (scenario(household), scenario(household, purchase_month=12),
              scenario(_citizens_low_income(household), loan_type="hdb"),
              scenario(household, prepayment=Prepayment(amount=50_000, after_months=12))):
        result, _, _ = run(s, policy)
        c, own = costs(result), ownership(result)
        f = result.frame
        assert c.downpayment + own.loan_repaid == pytest.approx(c.price) and own.owed == 0
        assert own.loan_repaid + own.interest == pytest.approx(f["instalment"].sum() + f["prepaid"].sum())
        assert f.loc[own.until, "instalment"] > 0 and f.loc[own.until, "loan_balance"] == pytest.approx(0, abs=0.01)
        assert 0 < own.running < f["running"].sum()
        assert c.upfront == pytest.approx(sum(c.paid_by.values()) - c.loan)


def test_ownership_stops_at_the_end_of_the_simulation(household, policy):
    older = household.model_copy(update={k: household.person(k).model_copy(update={"age": 50})
                                         for k in ("you", "partner")})
    result, _, _ = run(scenario(older, tenure_years=25), policy)
    own = ownership(result)
    assert own.until == len(result.frame) - 1
    assert own.owed > 0 and own.loan_repaid + own.owed == pytest.approx(result.plan.loan)


def test_costs_split_cash_and_etfs_as_advised(household, policy):
    s = scenario(household)
    result, baseline, _ = run(s, policy)
    need = money_needed(result, baseline, s)
    c = costs(result, need)
    assert c.paid_by["Investments to sell"] == pytest.approx(need.etf_to_sell)
    assert sum(c.paid_by.values()) == pytest.approx(c.total)


def test_money_needed_matches_what_the_simulation_paid(household, policy):
    for s in (scenario(household, purchase_month=12), scenario(household, owners="solo"),
              scenario(_citizens_low_income(household), loan_type="hdb")):
        result, baseline, _ = run(s, policy)
        need = money_needed(result, baseline, s)
        paid = sum(result.upfront[k] for k in ("cash", "etf", "cpf_you", "cpf_partner"))
        assert need.cash_only + need.cpf_payable == pytest.approx(paid)


def test_grants_reduce_what_cpf_or_cash_must_pay(household, policy):
    s = scenario(_citizens_low_income(household))
    result, baseline, _ = run(s, policy)
    need = money_needed(result, baseline, s)
    assert need.grants == 130_000
    eligible = sum(o.amount for o in result.plan.outflows if o.cpf_eligible)
    assert need.cpf_payable == pytest.approx(eligible - 130_000)


def test_later_purchase_uses_the_projected_balances_before_that_month(household, policy):
    s = scenario(household, purchase_month=12)
    result, baseline, _ = run(s, policy)
    need = money_needed(result, baseline, s)
    row = baseline.frame.loc[11]
    assert (need.have_cash, need.have_etf) == pytest.approx((row["cash"], row["etf"]))
    assert need.have_cpf == pytest.approx(row["oa_you"] + row["oa_partner"])


def test_short_of_cash_shows_a_negative_spare(household, policy):
    poor = household.model_copy(update={"cash": 10_000, "etf_value": 0})
    s = scenario(poor)
    result, baseline, summary = run(s, policy)
    assert money_needed(result, baseline, s).spare_cash < 0
    assert summary.rating == "Not feasible"


def test_money_left_after_buying(household, policy):
    s = scenario(household)
    result, _, _ = run(s, policy)
    left = money_left(result)
    f = result.frame
    assert left.move_in_month == result.plan.move_in_month
    assert left.after_move_in == pytest.approx(f.loc[left.move_in_month, "cash"] + f.loc[left.move_in_month, "etf"])
    assert left.lowest <= left.after_move_in
    assert left.later_month == 59
    assert left.later_cpf == pytest.approx(f.loc[59, "oa_you"] + f.loc[59, "oa_partner"])


def test_money_left_finds_when_cash_and_etfs_are_back_to_before_the_purchase(household, policy):
    s = scenario(household)
    result, baseline, _ = run(s, policy)
    before = money_needed(result, baseline, s).have_liquid
    left = money_left(result, before)
    f = result.frame
    m = left.recovered_month
    assert m is not None and m > left.lowest_month
    assert f.loc[m, "cash"] + f.loc[m, "etf"] >= before > f.loc[m - 1, "cash"] + f.loc[m - 1, "etf"]
    assert money_left(result, 1e12).recovered_month is None
    assert money_left(result).recovered_month is None


def test_nothing_needed_or_left_without_a_purchase(household, policy):
    s = scenario(household, purchase_month=None)
    result, baseline, _ = run(s, policy)
    assert money_needed(result, baseline, s) is None and money_left(result) is None


def test_when_to_buy_has_one_row_per_month(household, policy):
    table = when_to_buy(scenario(household), policy, [0, 6, 12], net_worth_month=119)
    assert list(table["month"]) == [0, 6, 12]
    assert set(table.columns) >= {"rating", "spare_cash", "lowest", "net_worth", "reasons"}
    assert table["spare_cash"].is_monotonic_increasing   # saving while renting: more to spare later


def test_net_worth_is_read_at_the_same_month_for_every_purchase_date(household, policy):
    table = when_to_buy(scenario(household), policy, [0, 24], net_worth_month=119)
    for m, worth in zip(table["month"], table["net_worth"]):
        result, _, _ = run(scenario(household, purchase_month=m), policy)
        assert worth == pytest.approx(result.frame.loc[119, "net_worth"])
    # the example pays S$3,000 rent: buying now beats waiting two years, even with ETFs at 6.5%
    assert table["net_worth"].iloc[0] > table["net_worth"].iloc[1]


def test_with_price_and_renovation_keeps_the_valuation_ratio_and_drops_items(household):
    prop = Property(price=600_000, valuation=570_000, renovation_items={"a": 10_000})
    s = with_price_and_renovation(scenario(household, prop), price=400_000, renovation=30_000)
    assert s.property.valuation == pytest.approx(380_000)
    assert s.property.renovation_total == 30_000 and s.property.renovation_items is None


def test_max_price_is_the_edge_of_comfortable(household, policy):
    s = scenario(household)
    top = max_price(s, policy)
    assert top is not None and 100_000 <= top < 2_000_000
    assert rating_at(s, policy, top) == "Comfortable"
    assert rating_at(s, policy, top + 5_000) != "Comfortable"


def test_cheaper_renovation_lets_you_pay_more_for_the_flat(household, policy):
    s = scenario(household)
    assert max_price(s, policy, renovation=20_000) >= max_price(s, policy, renovation=100_000)


def test_max_price_none_when_nothing_is_affordable(household, policy):
    poor = household.model_copy(update={"cash": 5_000, "etf_value": 0})
    assert max_price(scenario(poor), policy) is None


def test_affordability_grid_rates_every_price_and_renovation(household, policy):
    grid = affordability_grid(scenario(household), policy, [400_000, 600_000, 900_000], [30_000, 80_000])
    assert grid.shape == (2, 3)
    assert set(grid.stack()) <= {"Comfortable", "Acceptable", "Stretched", "Not feasible"}


def test_saving_plan_adds_up_to_what_you_will_have(household, policy):
    s = scenario(household, purchase_month=12)
    result, baseline, _ = run(s, policy)
    need = money_needed(result, baseline, s)
    plan = saving_plan(baseline, s, need)
    assert plan.months == 12
    assert plan.liquid.today == household.cash + household.etf_value
    assert plan.cpf.today == household.you.cpf_oa + household.partner.cpf_oa
    assert plan.liquid.by_then == pytest.approx(need.have_liquid)
    assert plan.cpf.by_then == pytest.approx(need.have_cpf)
    assert plan.liquid.added > 0 and plan.cpf.added > 0 and plan.cpf.growth > 0
    assert plan.liquid.added_per_month == pytest.approx(plan.liquid.added / 12)
    assert (plan.liquid_target, plan.cpf_target) == (need.cash_needed, need.cpf_payable)


def test_needed_per_month_closes_the_gap_with_the_same_growth():
    b = Build(today=10_000, added=24_000, growth=1_000, months=12)
    assert b.needed_per_month(47_000) == pytest.approx(3_000)
    assert b.needed_per_month(5_000) == 0
    assert Build(today=0, added=0, growth=0, months=0).needed_per_month(1_000) == math.inf   # cannot add anything
    assert Build(today=2_000, added=0, growth=0, months=0).needed_per_month(1_000) == 0


def test_by_source_uses_money_added_first_then_growth_then_today():
    pot = Build(today=100_000, added=30_000, growth=5_000, months=12)
    assert by_source(20_000, pot) == Sources(20_000, 0, 0)
    assert by_source(32_000, pot) == Sources(30_000, 2_000, 0)
    assert by_source(60_000, pot) == Sources(30_000, 5_000, 25_000)
    assert by_source(10_000, Build(today=50_000, added=0, growth=-3_000, months=0)) == Sources(0, 0, 10_000)


def test_by_source_counts_the_purchase_months_contribution_as_added():
    pot = Build(today=1_000, added=500, growth=20, months=12)
    assert by_source(3_120, pot, same_month=1_600) == Sources(2_100, 20, 1_000)
    assert by_source(1_200, pot, same_month=1_600) == Sources(500, 20, 680)    # the pot covers it: not needed


def test_cpf_from_today_never_exceeds_the_balance_today(household, policy):
    for start in (0, 6, 12, 18):
        for buy in (0, 12):
            hh = household.model_copy(update={"partner": household.partner.model_copy(
                update={"cpf_oa": 1_000, "income_starts_month": start})})
            s = scenario(hh, purchase_month=buy)
            result, baseline, _ = run(s, policy)
            pot = saving_plan(baseline, s, money_needed(result, baseline, s)).cpf_by["partner"]
            used = result.upfront["cpf_partner"]
            src = by_source(used, pot, float(result.frame.loc[buy, "oa_contrib_partner"]))
            assert src.today <= 1_000 + 0.01
            assert src.today + src.added + src.growth == pytest.approx(used)


def test_today_split_uses_bank_cash_above_the_buffer_then_etfs_then_the_buffer():
    assert today_split(10_000, cash=50_000, etf=100_000, buffer=30_000) == TodaySplit(10_000, 0, 0)
    assert today_split(40_000, cash=50_000, etf=100_000, buffer=30_000) == TodaySplit(20_000, 20_000, 0)
    assert today_split(40_000, cash=20_000, etf=15_000, buffer=30_000) == TodaySplit(0, 15_000, 25_000)


def test_saving_plan_splits_cpf_by_owner_and_counts_months_worked(household, policy):
    late = household.model_copy(update={"partner": household.partner.model_copy(update={"income_starts_month": 8})})
    s = scenario(late, purchase_month=12)
    result, baseline, _ = run(s, policy)
    plan = saving_plan(baseline, s, money_needed(result, baseline, s))
    you, partner = plan.cpf_by["you"], plan.cpf_by["partner"]
    assert (you.months, partner.months) == (12, 4)
    assert partner.added_per_month == pytest.approx(partner.added / 4)
    assert plan.cpf_target_by["you"] == pytest.approx(plan.cpf_target_by["partner"])   # 50/50 split
    assert plan.cpf.by_then == pytest.approx(you.by_then + partner.by_then)
    solo = scenario(household, purchase_month=12, owners="solo")
    r, b, _ = run(solo, policy)
    assert list(saving_plan(b, solo, money_needed(r, b, solo)).cpf_by) == ["you"]


def test_saving_plan_has_no_months_when_buying_now(household, policy):
    s = scenario(household)
    result, baseline, _ = run(s, policy)
    plan = saving_plan(baseline, s, money_needed(result, baseline, s))
    assert plan.months == 0 and plan.liquid.added == 0 and plan.liquid.by_then == plan.liquid.today


def test_prepayment_effect_compares_with_keeping_the_money(household, policy):
    s = scenario(household, prepayment=Prepayment(amount=50_000, after_months=36))
    result, _, _ = run(s, policy)
    effect = prepayment_effect(s, policy, result, [119])
    plain, _, _ = run(scenario(household), policy)
    assert effect.first_month == 37 and effect.prepaid == pytest.approx(50_000) and effect.penalties == 0
    assert effect.interest_saved == pytest.approx(plain.frame["loan_interest"].sum()
                                                  - result.frame["loan_interest"].sum())
    assert effect.last_payment < effect.last_payment_without
    # cash above the buffer first, ETFs for the rest; together they pay the loan, the penalty and selling fees
    assert effect.from_cash > 0 and effect.from_etf > 0
    assert effect.from_cash + effect.from_etf == pytest.approx(effect.prepaid + effect.penalties)
    assert effect.etf_fees == pytest.approx(effect.from_etf * household.etf_sell_fee_pct
                                            / (1 - household.etf_sell_fee_pct))
    assert effect.net_worth_gain[119] == pytest.approx(result.frame.loc[119, "net_worth"]
                                                       - plain.frame.loc[119, "net_worth"])
    # the example's ETFs return more than the loan costs: keeping the money invested wins after 10 years
    assert effect.net_worth_gain[119] < 0


def test_no_prepayment_effect_without_one(household, policy):
    s = scenario(household)
    assert prepayment_effect(s, policy, run(s, policy)[0], [119]) is None


@pytest.mark.parametrize("month", [0, 12])
@pytest.mark.parametrize("oa", [5_000, 90_000])
@pytest.mark.parametrize("owners", ["solo", "joint"])
def test_cpf_left_over_is_never_negative_and_cash_pays_what_cpf_cannot(household, policy, month, oa, owners):
    hh = household.model_copy(update={
        k: household.person(k).model_copy(update={"cpf_oa": oa}) for k in ("you", "partner")})
    s = Scenario(household=hh, property=Property(price=800_000),
                 decisions=Decisions(purchase_month=month, tenure_years=25, owners=owners))
    result, baseline, _ = run(s, policy)
    need = money_needed(result, baseline, s)
    assert need.cpf_available >= need.from_cpf - 0.5
    assert need.cash_to_pay == pytest.approx(need.cash_only + need.cpf_payable - need.from_cpf)
    assert (result.frame[["oa_you", "oa_partner"]] >= -1e-6).all().all()   # the simulated balances too


@pytest.mark.parametrize("cash, etf, spending", [
    (120_000, 200_000, 3_200),   # more cash than the buffer: the excess moves to ETFs
    (5_000, 50_000, 3_200),      # less than the buffer: savings fill it first
    (60_000, 50_000, 14_000),    # spends more than it earns
])
def test_saving_plan_splits_cash_and_etfs(household, policy, cash, etf, spending):
    hh = household.model_copy(update={"cash": cash, "etf_value": etf, "monthly_expenses": spending})
    s = Scenario(household=hh, property=Property(), decisions=Decisions(purchase_month=12, tenure_years=25))
    result, baseline, _ = run(s, policy)
    need = money_needed(result, baseline, s)
    plan = saving_plan(baseline, s, need)
    assert plan.cash.by_then == pytest.approx(need.have_cash)     # the same balances as the table above it
    assert plan.etf.by_then == pytest.approx(need.have_etf, abs=0.01)
    assert plan.cash.added + plan.etf.added == pytest.approx(plan.liquid.added)
    assert plan.cash.moved == -plan.etf.moved
    assert plan.cash.added * plan.liquid.added >= 0 and plan.etf.added * plan.liquid.added >= 0
    assert plan.cash_target + plan.etf_target == pytest.approx(plan.liquid_target)
