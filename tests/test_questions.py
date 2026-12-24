import pytest

from engine.household import Decisions, Property, Scenario
from engine.questions import (
    affordability_grid, costs, max_price, money_left, money_needed, rating_at, when_to_buy, with_price_and_renovation,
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


def test_costs_split_cash_and_etfs_as_advised(household, policy):
    s = scenario(household)
    result, baseline, _ = run(s, policy)
    need = money_needed(result, baseline, s)
    c = costs(result, need)
    assert c.paid_by["ETFs to sell"] == pytest.approx(need.etf_to_sell)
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
