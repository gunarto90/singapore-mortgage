import numpy as np
import pytest

from engine.household import PEOPLE, Decisions, IncomeShock, Prepayment, Property, Scenario, Shocks
from engine.loan import instalment
from engine.market import deterministic
from engine.purchase import oa_at
from engine.simulate import simulate

FLOW_IN = ["income_net", "cpf_contrib", "etf_gain", "cpf_interest", "property_gain", "grant"]
FLOW_OUT = ["rent", "expenses", "debt", "running", "loan_interest", "costs", "sell_fees"]


def run(household, policy, shocks=None, prop=None, **decisions):
    s = Scenario(household=household, property=prop or Property(),
                 decisions=Decisions(**decisions), shocks=shocks or Shocks())
    return simulate(s, policy, deterministic(s))


def _poor(household):
    poor = household.model_copy(update={"cash": 10_000, "etf_value": 0})
    return poor.model_copy(update={"you": poor.you.model_copy(update={"cpf_oa": 0}),
                                   "partner": poor.partner.model_copy(update={"cpf_oa": 0})})


def _citizens(household):
    """Citizen couple earning 6,000 a month in total (no bonus): Family Grant 80,000 + EHG 50,000."""
    return household.model_copy(update={
        "you": household.you.model_copy(update={"residency": "citizen", "gross_monthly_income": 4_000,
                                                 "bonus_months": 0}),
        "partner": household.partner.model_copy(update={"residency": "citizen", "gross_monthly_income": 2_000,
                                                         "bonus_months": 0}),
    })


def _crisis():
    return Shocks(market_crash_pct=0.35, market_crash_month=5,
                  income=[IncomeShock(person="you", factor=0, start_month=6, months=24)])


CONSERVATION_CASES = {
    "buy-month-6": lambda h: (h, {}, dict(purchase_month=6)),
    "buy-with-cov": lambda h: (h, dict(prop=Property(price=800_000, valuation=760_000)), dict(purchase_month=0)),
    "crash-and-job-loss": lambda h: (h, dict(shocks=_crisis()), dict(purchase_month=6)),
    "solo-owner": lambda h: (h, {}, dict(purchase_month=0, owners="solo")),
    "keep-renting": lambda h: (h, {}, dict(purchase_month=None)),
    "insolvent": lambda h: (_poor(h), {}, dict(purchase_month=0)),
    "forced-sale": lambda h: (h.model_copy(update={"monthly_expenses": 20_000}), {}, dict(purchase_month=None)),
    "citizens-grants-hdb-loan": lambda h: (_citizens(h), {}, dict(purchase_month=3, loan_type="hdb")),
    "prepay-in-lock-in-yearly": lambda h: (h, {}, dict(purchase_month=0, prepayment=Prepayment(
        amount=30_000, after_months=6, every_year=True))),
    "grants-cut-the-loan": lambda h: (_citizens(h), dict(prop=Property(price=300_000)), dict(purchase_month=0)),
}


@pytest.mark.parametrize("case", CONSERVATION_CASES.values(), ids=CONSERVATION_CASES.keys())
def test_conservation_every_month(household, policy, case):
    hh, kwargs, decisions = case(household)
    f = run(hh, policy, **kwargs, **decisions).frame
    start = hh.cash + hh.etf_value + sum(
        getattr(hh.person(k), a) for k in ("you", "partner") for a in ("cpf_oa", "cpf_sa", "cpf_ma"))
    prev = np.concatenate([[start], f["net_worth"].to_numpy()[:-1]])
    delta = f["net_worth"].to_numpy() - prev
    explained = f[FLOW_IN].sum(axis=1).to_numpy() - f[FLOW_OUT].sum(axis=1).to_numpy()
    np.testing.assert_allclose(delta, explained, atol=1e-4)


def test_baseline_and_purchase_identical_before_purchase(household, policy):
    buy = run(household, policy, purchase_month=12).frame
    rent = run(household, policy, purchase_month=None).frame
    cols = ["cash", "etf", "oa_you", "oa_partner", "net_worth"]
    np.testing.assert_allclose(buy.loc[:11, cols].to_numpy(), rent.loc[:11, cols].to_numpy())
    assert not np.allclose(buy.loc[12, "cash"] + buy.loc[12, "etf"], rent.loc[12, "cash"] + rent.loc[12, "etf"])


def test_rent_until_move_in_and_instalment_from_key_collection(household, policy):
    r = run(household, policy, purchase_month=0)
    f = r.frame
    assert r.feasible
    assert list(f.loc[0:3, "rent"] > 0) == [True, True, True, False]      # move in at month 3
    assert list(f.loc[0:2, "instalment"] > 0) == [False, True, True]       # keys at month 1
    assert f.loc[1, "instalment"] == pytest.approx(instalment(450_000, 0.026, 300))
    assert "purchase" in f.loc[0, "events"]


def test_cpf_pays_instalment_by_split(household, policy):
    f = run(household, policy, purchase_month=0, payment_split_pct=50).frame
    row = f.loc[2]
    assert row["instalment_cpf"] == pytest.approx(row["instalment"])  # both OAs cover their half
    f2 = run(household, policy, purchase_month=0, cpf_for_monthly_you=False,
             cpf_for_monthly_partner=False).frame
    assert f2.loc[2, "instalment_cpf"] == 0
    assert f2.loc[2, "instalment_cash"] == pytest.approx(f2.loc[2, "instalment"])


def test_solo_never_uses_partner_cpf(household, policy):
    f = run(household, policy, purchase_month=0, owners="solo").frame
    assert (f["cpf_used_partner"] == 0).all()
    assert f["cpf_used_you"].iloc[-1] > 0


def test_cpf_downpayment_cap_respected(household, policy):
    f = run(household, policy, purchase_month=0, cpf_downpayment_you=10_000,
            cpf_downpayment_partner=0, cpf_for_monthly_you=False, cpf_for_monthly_partner=False).frame
    assert f.loc[0, "cpf_used_you"] == pytest.approx(10_000)
    assert f.loc[0, "cpf_used_partner"] == 0


def test_loan_above_max_is_infeasible_and_keeps_renting(household, policy):
    r = run(household, policy, purchase_month=0, loan_amount=900_000)
    assert not r.feasible
    assert "LTV limit" in r.reasons[0]
    assert (r.frame["rent"] > 0).all()
    assert (r.frame["loan_balance"] == 0).all()


def test_too_little_money_is_infeasible(household, policy):
    poor = household.model_copy(update={"cash": 10_000, "etf_value": 0})
    poor = poor.model_copy(update={"you": poor.you.model_copy(update={"cpf_oa": 0}),
                                   "partner": poor.partner.model_copy(update={"cpf_oa": 0})})
    r = run(poor, policy, purchase_month=0)
    assert not r.feasible
    assert any("below the cash buffer" in x for x in r.reasons)
    assert "insolvent" in r.frame.loc[0, "events"]


def test_income_shock_reduces_take_home(household, policy):
    base = run(household, policy, purchase_month=None).frame
    shocked = run(household, policy, purchase_month=None,
                  shocks=Shocks(income=[IncomeShock(person="you", factor=0, start_month=3, months=6)])).frame
    assert shocked.loc[3, "take_home"] < base.loc[3, "take_home"]
    assert shocked.loc[9, "take_home"] == pytest.approx(base.loc[9, "take_home"])


def test_no_pay_or_cpf_contributions_before_the_partner_starts_work(household, policy):
    later = household.model_copy(update={"partner": household.partner.model_copy(update={"income_starts_month": 6})})
    base = run(household, policy, purchase_month=None).frame
    f = run(later, policy, purchase_month=None).frame
    you_only = run(household.model_copy(update={"partner": household.partner.model_copy(
        update={"gross_monthly_income": 0})}), policy, purchase_month=None).frame
    assert f.loc[3, "take_home"] == pytest.approx(you_only.loc[3, "take_home"])
    assert f.loc[3, "cpf_contrib"] == pytest.approx(you_only.loc[3, "cpf_contrib"])
    assert (f.loc[:5, "oa_contrib_partner"] == 0).all()
    assert f.loc[6, "take_home"] == pytest.approx(base.loc[6, "take_home"])
    # 6 months worked by the first bonus month: half a bonus, so half the bonus CPF
    salary_oa = f.loc[10, "oa_contrib_partner"]
    assert f.loc[11, "oa_contrib_partner"] - salary_oa == pytest.approx(
        (base.loc[11, "oa_contrib_partner"] - base.loc[10, "oa_contrib_partner"]) / 2)
    for k in PEOPLE:   # the HDB loan rule's OA matches the monthly loop for a late starter too
        assert oa_at(later.person(k), k, 24, Shocks(), policy.cpf) == pytest.approx(
            f.loc[23, f"oa_{k}"] + f.loc[24, f"oa_contrib_{k}"])


def test_only_cpf_oa_pays_for_the_flat(household, policy):
    """SA and MA are the same as when renting: every CPF payment comes out of OA."""
    for loan_type in ("bank", "hdb"):
        hh = _citizens(household)
        r = run(hh, policy, purchase_month=6, loan_type=loan_type)
        rent = run(hh, policy, purchase_month=None).frame
        for k in PEOPLE:
            for account in ("sa", "ma"):
                assert r.frame[f"{account}_{k}"].tolist() == pytest.approx(rent[f"{account}_{k}"].tolist())
            assert (r.frame[f"oa_{k}"] >= -0.01).all()
            used = r.frame[f"cpf_used_{k}"].iloc[-1] - r.plan.grant_by.get(k, 0)
            assert used == pytest.approx(r.upfront[f"cpf_{k}"] + r.frame[f"instalment_cpf_{k}"].sum())


def test_rent_rises_every_12_months_until_move_in(household, policy):
    rising = household.model_copy(update={"rent": 3_000, "rent_growth": 0.05})
    r = run(rising, policy, purchase_month=20)
    rent, move_in = r.frame["rent"], r.plan.move_in_month
    assert rent[0] == rent[11] == 3_000
    assert rent[12] == pytest.approx(3_150)
    assert rent[move_in - 1] > 0 and (rent[move_in:] == 0).all()


def test_market_crash_hits_etf(household, policy):
    crash = run(household, policy, purchase_month=None, shocks=Shocks(market_crash_pct=0.35, market_crash_month=0))
    base = run(household, policy, purchase_month=None)
    monthly = (1 + household.etf_return) ** (1 / 12) - 1
    lost = base.frame.loc[0, "etf"] - crash.frame.loc[0, "etf"]
    assert lost == pytest.approx(0.35 * household.etf_value * (1 + monthly))
    assert "market_crash" in crash.frame.loc[0, "events"]


def test_loan_paid_off_by_end_of_tenure(household, policy):
    f = run(household, policy, purchase_month=0, tenure_years=20).frame
    assert f.loc[1 + 20 * 12 - 1, "loan_balance"] == 0
    assert f.loc[1 + 20 * 12, "instalment"] == 0


def test_upfront_sources_add_up_to_purchase_outflows(household, policy):
    r = run(household, policy, purchase_month=0)
    total_outflows = sum(o.amount for o in r.plan.outflows)
    assert sum(r.upfront.values()) == pytest.approx(total_outflows)
    assert r.upfront["cpf_you"] > 0 and r.upfront["cpf_partner"] > 0


def test_etf_sales_during_move_in_overlap_are_not_forced(household, policy):
    f = run(household, policy, purchase_month=0).frame
    assert not f.loc[0:2, "events"].str.contains("forced_sale").any()


def test_forced_sale_when_spending_exceeds_income(household, policy):
    broke = household.model_copy(update={"monthly_expenses": 20_000})
    f = run(broke, policy, purchase_month=None).frame
    assert "forced_sale" in f.loc[0, "events"]


def test_grants_pay_part_of_the_price_and_are_owed_back_to_cpf(household, policy):
    r = run(_citizens(household), policy, purchase_month=0)
    assert r.feasible
    assert r.upfront["grant"] == pytest.approx(130_000)
    assert sum(r.upfront.values()) == pytest.approx(sum(o.amount for o in r.plan.outflows))
    f = r.frame
    assert f.loc[0, "grant"] == pytest.approx(130_000)
    # each owner's grant share counts as CPF used, on top of their own OA, and so is owed back on sale
    assert f.loc[0, "cpf_used_you"] == pytest.approx(r.upfront["cpf_you"] + 65_000)  # no instalment yet
    assert f.loc[12, "accrued_you"] > 0


def test_hdb_loan_uses_oa_above_20k_even_with_cpf_caps_at_zero(household, policy):
    r = run(_citizens(household), policy, purchase_month=0, loan_type="hdb",
            cpf_downpayment_you=0, cpf_downpayment_partner=0)
    assert r.upfront["cpf_you"] >= 70_000 - 1e-6 and r.upfront["cpf_partner"] >= 50_000 - 1e-6


def test_hdb_loan_uses_the_hdb_rate_not_the_rate_sliders(household, policy):
    r = run(_citizens(household), policy, purchase_month=0, loan_type="hdb", rate_fixed=0.05, rate_float=0.06)
    f = r.frame
    assert r.feasible
    assert (f.loc[1:, "rate"] == policy.hdb_loan.rate).all()
    assert f.loc[1, "instalment"] == pytest.approx(instalment(r.plan.loan, policy.hdb_loan.rate, 300))


def test_zero_hdb_rate_is_used_not_replaced(household, policy):
    zero = policy.model_copy(update={"hdb_loan": policy.hdb_loan.model_copy(update={"rate": 0.0})})
    s = Scenario(household=_citizens(household), decisions=Decisions(purchase_month=0, loan_type="hdb"))
    f = simulate(s, zero, deterministic(s)).frame
    assert f.loc[1, "rate"] == 0.0


def _prepay(household, policy, **prepayment):
    return run(household, policy, purchase_month=0, prepayment=Prepayment(**prepayment)).frame


def test_early_repayment_cuts_the_balance_once_after_this_months_instalment(household, policy):
    plain = run(household, policy, purchase_month=0).frame
    f = _prepay(household, policy, amount=50_000, after_months=36)
    m = 1 + 36   # keys the month after purchase
    np.testing.assert_allclose(f.loc[:m - 1, "loan_balance"], plain.loc[:m - 1, "loan_balance"])
    assert f.loc[m, "prepaid"] == pytest.approx(50_000)
    assert f.loc[m, "loan_balance"] == pytest.approx(plain.loc[m, "loan_balance"] - 50_000)
    assert f["prepaid"].sum() == pytest.approx(50_000)
    assert f["loan_interest"].sum() < plain["loan_interest"].sum()


def test_same_instalment_ends_the_loan_sooner(household, policy):
    plain = run(household, policy, purchase_month=0).frame
    f = _prepay(household, policy, amount=50_000, after_months=36)
    assert f.loc[38, "instalment"] == pytest.approx(plain.loc[38, "instalment"], rel=0.01)
    last = f.index[f["instalment"] > 0][-1]
    assert last < plain.index[plain["instalment"] > 0][-1]
    assert f.loc[last, "loan_balance"] == 0


def test_lower_instalment_keeps_the_end_date(household, policy):
    plain = run(household, policy, purchase_month=0).frame
    f = _prepay(household, policy, amount=50_000, after_months=36, keep_instalment=False)
    assert f.loc[38, "instalment"] < plain.loc[38, "instalment"] * 0.95
    assert f.index[f["instalment"] > 0][-1] == plain.index[plain["instalment"] > 0][-1]


def test_bank_lock_in_penalty_only_inside_the_fixed_period(household, policy):
    inside = _prepay(household, policy, amount=40_000, after_months=12)        # fixed for 2 years
    after = _prepay(household, policy, amount=40_000, after_months=24)
    assert inside["prepay_penalty"].sum() == pytest.approx(40_000 * 0.015)
    assert after["prepay_penalty"].sum() == 0


def test_hdb_loan_has_no_early_repayment_penalty(household, policy):
    f = run(_citizens(household), policy, purchase_month=0, loan_type="hdb",
            prepayment=Prepayment(amount=20_000, after_months=6)).frame
    assert f["prepaid"].sum() == pytest.approx(20_000) and f["prepay_penalty"].sum() == 0


def test_yearly_repayments_stop_when_the_loan_is_paid_off(household, policy):
    f = _prepay(household, policy, amount=100_000, after_months=24, every_year=True)
    months = list(f.index[f["prepaid"] > 0])
    assert months[:2] == [25, 37]
    last = months[-1]
    assert f.loc[last, "loan_balance"] == 0 and f.loc[last + 1:, "instalment"].sum() == 0
    assert f["prepaid"].sum() < 100_000 * len(months)   # the last one only pays what was left


def test_early_repayment_never_uses_the_buffer_and_warns_when_short(household, policy):
    poor = household.model_copy(update={"etf_value": 0})
    s = Scenario(household=poor, decisions=Decisions(purchase_month=0, prepayment=Prepayment(
        amount=1_000_000, after_months=24)))
    r = simulate(s, policy, deterministic(s))
    f, plain = r.frame, run(poor, policy, purchase_month=0).frame
    m = 25
    assert 0 < f.loc[m, "prepaid"] < 1_000_000
    assert f.loc[m, "cash"] == pytest.approx(plain.loc[m, "cash"])   # only cash above the buffer went
    assert "buffer_breach" not in f.loc[m, "events"]
    assert any("Early repayment" in w for w in r.warnings)


def _cpf_used(f):
    return f["cpf_used_you"].iloc[-1] + f["cpf_used_partner"].iloc[-1]


def test_bank_loan_cpf_goes_past_the_valuation_limit_up_to_the_withdrawal_limit(household, policy):
    r = run(household, policy, purchase_month=0)
    vl, wl = r.plan.cpf_limit, r.plan.cpf_withdrawal_limit
    assert wl == pytest.approx(vl * policy.cpf.withdrawal_limit_pct)
    assert vl < _cpf_used(r.frame) <= wl + 1e-6
    assert any("usual limit for this flat" in w and "in total" in w for w in r.warnings)


def test_no_cpf_past_the_valuation_limit_below_the_basic_retirement_sum(household, policy):
    strict = policy.model_copy(update={"cpf": policy.cpf.model_copy(update={"basic_retirement_sum": 1e9})})
    r = run(household, strict, purchase_month=0)
    assert _cpf_used(r.frame) == pytest.approx(r.plan.cpf_limit)


def test_hdb_loan_stops_at_the_valuation_limit(household, policy):
    r = run(_citizens(household), policy, purchase_month=0, loan_type="hdb")
    assert r.plan.cpf_withdrawal_limit == r.plan.cpf_limit
    assert _cpf_used(r.frame) <= r.plan.cpf_limit + 1e-6


def test_foreign_spouse_has_no_cpf(household, policy):
    foreign = household.model_copy(update={"partner": household.partner.model_copy(
        update={"residency": "foreigner", "cpf_oa": 0, "cpf_sa": 0, "cpf_ma": 0})})
    local = run(household, policy, purchase_month=None, owners="solo").frame
    f = run(foreign, policy, purchase_month=None, owners="solo").frame
    for col in ("oa_partner", "sa_partner", "ma_partner"):
        assert (f[col] == 0).all()
    assert (f["oa_you"] == local["oa_you"]).all()
    # no employee CPF deducted: take-home is higher by about 20% of the partner's pay
    assert f.loc[0, "take_home"] - local.loc[0, "take_home"] > 0.15 * household.partner.gross_monthly_income
